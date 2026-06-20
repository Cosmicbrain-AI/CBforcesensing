"""Tests for the parts of FACTR 2 that run without torch.

The NEXT model training test is in test_next_model.py and skips if torch is
absent. Everything here is pure numpy. Run: pytest -q
"""

import numpy as np

from factr2.utils.torque import current_to_torque, external_torque, contact_score
from factr2.utils.synth import synth_freespace, synth_contact
from factr2.next.features import (
    FeatureConfig, tracking_error, per_step_features, make_windows, build_inputs, RollingBuffer,
)
from factr2.first.contact import ContactConfig, hysteresis_contact, contact_onsets, contact_from_torque
from factr2.first.phases import Phase, label_phases, label_from_torque, phase_counts
from factr2.first.sampler import ResampleConfig, FirstSampler, sampling_distribution, phase_weights
from factr2.baselines.dynamics import AnalyticMockDynamics
from factr2.baselines.disturbance import filic_external_torque, MomentumObserver
from factr2.teleop.feedback import FeedbackConfig, feedback_torque


# ---- torque utils --------------------------------------------------------------

def test_current_to_torque_and_residual():
    K = np.array([0.5, 1.0, 2.0])
    I = np.array([2.0, 1.0, 0.5])
    tau_m = current_to_torque(I, K)
    assert np.allclose(tau_m, [1.0, 1.0, 1.0])
    tau_ext = external_torque(tau_m, np.array([0.2, 0.2, 0.2]))
    assert np.allclose(tau_ext, [0.8, 0.8, 0.8])


def test_contact_score_l1():
    tau = np.array([[1.0, -2.0, 0.5]])
    assert np.allclose(contact_score(tau), [3.5])


# ---- NEXT features -------------------------------------------------------------

def test_tracking_error_and_feature_stack():
    q = np.zeros((4, 3))
    q_cmd = np.ones((4, 3))
    assert np.allclose(tracking_error(q, q_cmd), 1.0)
    cfg = FeatureConfig(history=2)
    qdot = np.zeros((4, 3))
    feat = per_step_features(q, qdot, tracking_error(q, q_cmd), cfg)
    assert feat.shape == (4, 9)   # q(3) + qdot(3) + dq_d(3)


def test_window_shape_and_left_pad():
    cfg = FeatureConfig(history=5, use_velocity=False, use_tracking_error=False)
    per_step = np.arange(10).reshape(10, 1).astype(float)
    w = make_windows(per_step, cfg)
    assert w.shape == (10, 5, 1)
    # first window is left-padded with the first value
    assert np.allclose(w[0].reshape(-1), [0, 0, 0, 0, 0])
    # last window is the last 5 timesteps
    assert np.allclose(w[-1].reshape(-1), [5, 6, 7, 8, 9])


def test_build_inputs_length_matches():
    data = synth_freespace(n_steps=200, n_joints=6, seed=0)
    cfg = FeatureConfig(history=50)
    w = build_inputs(data["q"], data["qdot"], data["q_cmd"], cfg)
    assert w.shape == (200, 50, 18)


def test_rolling_buffer_matches_offline_window():
    cfg = FeatureConfig(history=10)
    data = synth_freespace(n_steps=60, n_joints=6, seed=2)
    offline = build_inputs(data["q"], data["qdot"], data["q_cmd"], cfg)
    buf = RollingBuffer(cfg, n_joints=6)
    for t in range(60):
        buf.push(data["q"][t], data["qdot"][t], data["q_cmd"][t])
    # last online window should equal the last offline window
    assert np.allclose(buf.window()[0], offline[-1])


# ---- FIRST contact + phases ----------------------------------------------------

def test_hysteresis_avoids_chatter():
    # score crosses between t_low and t_high; indicator should hold its state
    score = np.array([0.0, 2.5, 1.5, 1.5, 0.5, 1.5, 2.5, 1.5, 0.0])
    cfg = ContactConfig(t_high=2.0, t_low=1.0)
    c = hysteresis_contact(score, cfg)
    # on at idx1 (>=2), holds through the 1.5 band, off at idx4 (<=1.0)
    assert c.tolist() == [0, 1, 1, 1, 0, 0, 1, 1, 0]


def test_onset_detection():
    c = np.array([0, 0, 1, 1, 0, 1, 1])
    assert contact_onsets(c).tolist() == [2, 5]


def test_phase_labeling_precontact_window():
    # contact at t=10..12; control_hz=3 -> pre-contact at t=7,8,9
    c = np.zeros(15, dtype=int)
    c[10:13] = 1
    onsets = contact_onsets(c)
    labels = label_phases(c, onsets, control_hz=3)
    assert (labels[7:10] == Phase.PRE_CONTACT).all()
    assert (labels[10:13] == Phase.CONTACT).all()
    assert (labels[:7] == Phase.FREE).all()


def test_label_from_torque_on_synth_contact():
    data = synth_contact(n_steps=1500, n_joints=6, seed=3, n_events=4)
    labels = label_from_torque(data["tau_ext_true"], control_hz=30,
                               cfg=ContactConfig(t_high=2.0, t_low=0.8))
    counts = phase_counts(labels)
    assert counts["contact"] > 0
    assert counts["pre_contact"] > 0
    assert counts["free"] > counts["contact"]   # free space dominates


# ---- FIRST sampler -------------------------------------------------------------

def test_sampling_distribution_normalized_and_weighted():
    labels = np.array([Phase.FREE, Phase.PRE_CONTACT, Phase.CONTACT, Phase.FREE])
    cfg = ResampleConfig(w_free=1.0, w_pre_contact=5.0, w_contact=1.0)
    p = sampling_distribution(labels, cfg)
    assert abs(p.sum() - 1.0) < 1e-9
    # pre-contact datapoint has the highest probability
    assert np.argmax(p) == 1


def test_first_sampler_upsamples_precontact():
    rng = np.random.default_rng(0)
    labels = np.array([Phase.FREE] * 90 + [Phase.PRE_CONTACT] * 5 + [Phase.CONTACT] * 5)
    cfg = ResampleConfig(w_free=1.0, w_pre_contact=5.0, w_contact=1.0)
    sampler = FirstSampler(labels, cfg, seed=0)
    frac = sampler.effective_fraction(labels)
    # pre-contact is 5% of data but should get well above 5% of samples
    assert frac["pre_contact"] > 0.15
    # empirical draw matches the expected fraction
    idx = sampler.sample(20000)
    drawn_pc = np.mean(labels[idx] == Phase.PRE_CONTACT)
    assert abs(drawn_pc - frac["pre_contact"]) < 0.03


def test_cap_screwing_ratio():
    cfg = ResampleConfig.cap_screwing()
    assert (cfg.w_free, cfg.w_pre_contact, cfg.w_contact) == (1.0, 3.0, 3.0)


# ---- baselines -----------------------------------------------------------------

def test_filic_recovers_injected_contact():
    dyn = AnalyticMockDynamics(n_joints=6)
    q = np.zeros((1, 6)); qd = np.zeros((1, 6)); qdd = np.zeros((1, 6))
    g = dyn.gravity(q[0])
    injected = np.array([0, 1.0, 0, -2.0, 0, 0.5])
    tau_m = (g + injected)[None]
    est = filic_external_torque(dyn, q, qd, qdd, tau_m)
    assert np.allclose(est, injected, atol=1e-9)


def test_momentum_observer_converges_in_freespace():
    dyn = AnalyticMockDynamics(n_joints=3, g_scale=0.0)  # no gravity, pure inertia
    T = 400
    q = np.zeros((T, 3)); qd = np.zeros((T, 3))
    tau_m = np.zeros((T, 3))   # free space, no contact -> tau_ext should stay ~0
    obs = MomentumObserver(dyn, gain=50.0, dt=0.01)
    out = obs.run(q, qd, tau_m)
    assert np.allclose(out[-1], 0.0, atol=1e-6)


# ---- teleop --------------------------------------------------------------------

def test_feedback_torque_scaling_and_clip():
    cfg = FeedbackConfig(gain=2.0, scale_for_comfort=0.5, clip=3.0)
    tau = feedback_torque(np.array([1.0, 10.0, -10.0]), cfg)
    # 1.0 * 2 * 0.5 = 1.0 ; 10 * 2 * 0.5 = 10 -> clipped to 3
    assert np.allclose(tau, [1.0, 3.0, -3.0])
