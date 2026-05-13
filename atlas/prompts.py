from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ClassificationTask:
    name: str
    instruction: str
    label_map: Dict[int, str]

    @property
    def label_texts(self) -> List[str]:
        return [self.label_map[i] for i in sorted(self.label_map.keys())]


TASKS: Dict[str, ClassificationTask] = {
    "ag_news": ClassificationTask(
        name="ag_news",
        instruction=(
            "You are a helpful news classifier. "
            "Classify the following news article into one of four categories: "
            "World, Sports, Business, Sci/Tech."
        ),
        label_map={0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"},
    ),
}

def get_task(task_name: str) -> ClassificationTask:
    key = task_name.lower()
    if key not in TASKS:
        raise KeyError(f"Unknown task {task_name!r}. Available: {sorted(TASKS)}")
    return TASKS[key]

def build_prompt(task: ClassificationTask, text: str) -> str:
    return (
        f"{task.instruction}\n\n"
        f"Input: {text}\n\n"
        f"Label options: {', '.join(task.label_texts)}\n"
        "Label:"
    )
