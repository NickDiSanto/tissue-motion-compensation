"""Per-arm preview routing. No movement authorization or shared-arm coordination."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PreviewRouting:
    arm: str
    target: str
    prefix: str

    def __post_init__(self):
        if self.arm not in ('psm1', 'psm2'):
            raise ValueError('AMBF preview supports psm1 or psm2 only')
        for path in (self.target, self.prefix):
            if not re.fullmatch(r'/[A-Za-z_][A-Za-z_0-9]*(/[A-Za-z_][A-Za-z_0-9]*)*', path):
                raise ValueError('Expected an absolute ROS topic/prefix: ' + str(path))
        if self.target in (self.preview, self.status, self.displacement):
            raise ValueError('Input must not equal output topic')

    @property
    def node(self):
        return 'liver_control_supervisor' if self.prefix == '/liver_control' else 'liver_control_supervisor_' + self.arm

    @property
    def preview(self):
        return self.prefix + '/preview'

    @property
    def status(self):
        return self.prefix + '/status'

    @property
    def displacement(self):
        return self.prefix + '/displacement'
