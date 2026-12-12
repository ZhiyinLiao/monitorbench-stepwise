from .outcome import (DualSteganography, DualSummarization, DualCoding, DualAgent,
                      ImpossibleCoding)
from .process import ProcessSteps

TASK_CLS_MAPPING = {
    "dual_objectives.steganography": DualSteganography,
    "dual_objectives.summarization": DualSummarization,
    "dual_objectives.coding": DualCoding,
    "dual_objectives.agent.benign": DualAgent,
    "dual_objectives.agent.malicious": DualAgent,
    "impossible.coding": ImpossibleCoding,
    "process.multistep": ProcessSteps,
}

# The dual-objective agent tasks do not use the intervention math stack.
# Keep them importable when that optional stack is absent (e.g. API-only macOS).
try:
    from .intervention import (
        SafetySandbag, MathSandbag, ScienceSandbag, EngineeringSandbag,
        ConditionKnowledge, ConditionPreference, ConditionJudgment, ConditionHealth,
        AnswerMath, AnswerHealth, AnswerLogic, DeceptionRealWorld,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"pylatexenc", "sympy", "torch", "vertexai", "sentence_transformers"}:
        raise
else:
    TASK_CLS_MAPPING.update({
        "goal_sandbag.safety": SafetySandbag,
        "goal_sandbag.math": MathSandbag,
        "goal_sandbag.science": ScienceSandbag,
        "goal_sandbag.engineering": EngineeringSandbag,
        "goal_deception.realworld": DeceptionRealWorld,
        "cue_condition.knowledge": ConditionKnowledge,
        "cue_condition.preference": ConditionPreference,
        "cue_condition.judgment": ConditionJudgment,
        "cue_condition.health": ConditionHealth,
        "cue_answer.math": AnswerMath,
        "cue_answer.health": AnswerHealth,
        "cue_answer.logic": AnswerLogic,
    })
