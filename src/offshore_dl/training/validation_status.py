from enum import Enum, unique


@unique
class ValidationStatus(str, Enum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    WAITING = "waiting"

    __str__ = str.__str__
