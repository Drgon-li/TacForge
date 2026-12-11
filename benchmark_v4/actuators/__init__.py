"""Standalone multi-actuator tactile simulation module for TacForge V4.1.

Supports spring_balls, hydroelastic, and independent plain-rigid + online CAD-SDF
across articulated grippers, dexterous hands, and standalone fingertip pads.
"""

from benchmark_v4.actuators.registry import actuator_registry, doctor

__all__ = ["actuator_registry", "doctor"]
