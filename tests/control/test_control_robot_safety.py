"""Deterministic fault injection with an explicitly synthetic six-axis fixture."""
from dataclasses import replace
import unittest
import numpy as np
from liver_tracking.control.robot_safety import Limits, Feedback, Geometry, SafetyGate

N=6
Q=np.zeros(N)
STEP=np.array([0.0001,0,0,0,0,0])
DT=.01
NOW=1.
PROFILE=Limits('synthetic_fixture',('R','R','P','R','R','R'),
    (-1.,)*N,(1.,)*N,(.3,)*N,(5.,)*N,(600.,)*N,(2.,)*N,(.01,)*N,
    (-.1,)*3,(.1,)*3,.003,.00003,.05,.001,.0005,True,2.,.2,.1,.05,10,.1)
FEEDBACK=Feedback(PROFILE.model,NOW,Q,Q,Q,Q,Q,np.zeros(3),np.zeros(3),True,True,True,NOW)
# A manufactured analytic fixture; no PSM/KUKA kinematics or clinical limits.
# first two joints move 0.1 m/rad; prismatic axis moves 1 m/m.
J=np.diag([.1,.1,1.,1.,1.,1.])
def geom(q):
    return Geometry(J[:3]@q,J,.01,.01,.01,0.)

def run(profile=PROFILE, feedback=FEEDBACK, q=STEP, g=geom, dt=DT, target=None, now=NOW, model=PROFILE.model):
    if target is None: target=J[:3]@q
    return SafetyGate(profile,model).evaluate(q,target,feedback,g,now,dt)

class SafetyTests(unittest.TestCase):
    def test_nominal(self):
        v=run(); self.assertTrue(v.permitted); self.assertEqual(v.samples_checked,11)
    def test_missing_model(self): self.assertEqual(run(profile=None).reason,'MODEL_PROFILE_MISSING')
    def test_wrong_model(self): self.assertEqual(run(model='unknown_KUKA').reason,'MODEL_OR_FEEDBACK_MISMATCH')
    def test_missing_feedback(self): self.assertEqual(run(feedback=None).reason,'MODEL_OR_FEEDBACK_MISMATCH')
    def test_bad_profile(self): self.assertFalse(run(profile=replace(PROFILE,velocity=(0.,)*N)).permitted)
    def test_stale_joints(self): self.assertEqual(run(feedback=replace(FEEDBACK,stamp=.8)).reason,'STALE_JOINT_FEEDBACK')
    def test_future_joints(self): self.assertEqual(run(feedback=replace(FEEDBACK,stamp=1.01)).reason,'STALE_JOINT_FEEDBACK')
    def test_stale_scene(self): self.assertEqual(run(feedback=replace(FEEDBACK,scene_stamp=.8)).reason,'STALE_SCENE')
    def test_watchdog(self): self.assertEqual(run(dt=.06).reason,'WATCHDOG_TIMESTEP')
    def test_zero_dt(self): self.assertEqual(run(dt=0).reason,'WATCHDOG_TIMESTEP')
    def test_estop(self): self.assertEqual(run(feedback=replace(FEEDBACK,estop_clear=False)).reason,'ESTOP_OR_UNKNOWN')
    def test_unknown_estop(self): self.assertEqual(run(feedback=replace(FEEDBACK,estop_clear=None)).reason,'ESTOP_OR_UNKNOWN')
    def test_interlock(self): self.assertEqual(run(feedback=replace(FEEDBACK,interlock_ok=False)).reason,'INTERLOCK_OR_UNKNOWN')
    def test_comms(self): self.assertEqual(run(feedback=replace(FEEDBACK,comms_ok=False)).reason,'COMMUNICATION_OR_UNKNOWN')
    def test_position(self): self.assertEqual(run(q=np.ones(N)).reason,'JOINT_POSITION')
    def test_position_margin(self): self.assertEqual(run(q=np.array([.995,0,0,0,0,0])).reason,'JOINT_POSITION')
    def test_measured_position(self): self.assertEqual(run(feedback=replace(FEEDBACK,q=np.ones(N))).reason,'JOINT_POSITION')
    def test_velocity(self): self.assertEqual(run(profile=replace(PROFILE,velocity=(.005,)*N)).reason,'JOINT_VELOCITY')
    def test_measured_velocity(self): self.assertEqual(run(feedback=replace(FEEDBACK,velocity=np.ones(N))).reason,'JOINT_VELOCITY')
    def test_acceleration(self): self.assertEqual(run(profile=replace(PROFILE,acceleration=(.5,)*N)).reason,'JOINT_ACCELERATION')
    def test_jerk(self): self.assertEqual(run(profile=replace(PROFILE,jerk=(50.,)*N)).reason,'JOINT_JERK')
    def test_effort(self): self.assertEqual(run(feedback=replace(FEEDBACK,effort=np.ones(N)*3)).reason,'JOINT_EFFORT')
    def test_force(self): self.assertEqual(run(feedback=replace(FEEDBACK,force=[3,0,0])).reason,'TOOL_FORCE')
    def test_torque(self): self.assertEqual(run(feedback=replace(FEEDBACK,torque=[.3,0,0])).reason,'TOOL_TORQUE')
    def test_no_geometry(self): self.assertEqual(run(g=None).reason,'GEOMETRY_UNAVAILABLE')
    def test_nan_joint(self): self.assertEqual(run(q=np.full(N,np.nan)).reason,'INVALID_OR_MISSING_EVIDENCE')
    def test_nan_jacobian(self): self.assertEqual(run(g=lambda q:replace(geom(q),jacobian=np.full((6,N),np.nan))).reason,'INVALID_JACOBIAN')
    def test_singularity(self): self.assertEqual(run(g=lambda q:replace(geom(q),jacobian=np.zeros((6,N)))).reason,'SINGULARITY')
    def test_workspace(self): self.assertEqual(run(g=lambda q:replace(geom(q),tip=[.2,0,0])).reason,'CARTESIAN_WORKSPACE')
    def test_self_collision(self): self.assertEqual(run(g=lambda q:replace(geom(q),self_clearance=-.001)).reason,'SELF_COLLISION')
    def test_tissue_collision(self): self.assertEqual(run(g=lambda q:replace(geom(q),tissue_clearance=.0005)).reason,'TISSUE_COLLISION')
    def test_environment_collision(self): self.assertEqual(run(g=lambda q:replace(geom(q),environment_clearance=0)).reason,'ENVIRONMENT_COLLISION')
    def test_interior_collision(self):
        def collision(q): return replace(geom(q),tissue_clearance=-.001 if .000045<q[0]<.000055 else .01)
        self.assertEqual(run(g=collision).reason,'TISSUE_COLLISION')
    def test_unknown_clearance(self): self.assertEqual(run(g=lambda q:replace(geom(q),self_clearance=np.nan)).reason,'SELF_COLLISION')
    def test_rcm_violation(self): self.assertEqual(run(g=lambda q:replace(geom(q),rcm_error=.001)).reason,'RCM_ERROR_OR_UNKNOWN')
    def test_rcm_unknown(self): self.assertEqual(run(g=lambda q:replace(geom(q),rcm_error=None)).reason,'RCM_ERROR_OR_UNKNOWN')
    def test_rcm_not_applicable(self): self.assertTrue(run(profile=replace(PROFILE,rcm_required=False),g=lambda q:replace(geom(q),rcm_error=None)).permitted)
    def test_cartesian_step(self): self.assertEqual(run(profile=replace(PROFILE,cartesian_step=.000005)).reason,'CARTESIAN_STEP')
    def test_cartesian_speed(self): self.assertEqual(run(profile=replace(PROFILE,cartesian_speed=.0005)).reason,'CARTESIAN_SPEED')
    def test_endpoint_mismatch(self): self.assertEqual(run(target=[.01,0,0]).reason,'IK_ENDPOINT_MISMATCH')
    def test_provider_exception(self):
        def broken(q): raise RuntimeError('fixture missing')
        self.assertEqual(run(g=broken).reason,'INVALID_OR_MISSING_EVIDENCE')
    def test_latched(self):
        gate=SafetyGate(PROFILE,PROFILE.model)
        bad=gate.evaluate(STEP,J[:3]@STEP,replace(FEEDBACK,estop_clear=False),geom,NOW,DT)
        self.assertFalse(bad.permitted)
        self.assertEqual(gate.evaluate(STEP,J[:3]@STEP,FEEDBACK,geom,NOW,DT).reason,bad.reason)
        self.assertTrue(run().permitted)

if __name__=='__main__': unittest.main()
