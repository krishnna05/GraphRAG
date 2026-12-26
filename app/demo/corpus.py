"""Small fictional corpus. Each passage is a complete, separately cited document."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from app.services.minilm import REVISION

DOCUMENTS = {
    "Assignment workflow": "When a project owner assigns a task, TaskBoard sends an event to the notification service.",
    "Notification delivery": "The notification service sends an in-app alert to the assignee. It does not send an email.",
    "Project permissions": "Only project owners can change a task deadline. Project members can update task status.",
    "Dashboard filters": "The dashboard filters tasks by project, status and assignee. An overdue filter shows unfinished tasks past their deadline.",
    "Activity history": "TaskBoard records status changes in the activity history. Project members can review the history for 90 days.",
    "Retention policy": "After 90 days, the archive service removes activity entries. The original tasks remain on the dashboard.",
}
LINKS = [
    (0, "triggers", 1),
    (2, "controls", 0),
    (2, "allows changes tracked in", 4),
    (3, "shows assignments from", 0),
    (4, "expires under", 5),
    (5, "preserves tasks on", 3),
]
# Each example selects original sentences by document and sentence index.
EXAMPLES = {
    "How does TaskBoard notify someone about a new assignment?": [(0, 0), (1, 0), (1, 1)],
    "Who can change a deadline and how do I find overdue work?": [(2, 0), (3, 1)],
    "What happens to tasks when activity history expires?": [(4, 1), (5, 0), (5, 1)],
}
TEXTS = list(DOCUMENTS.values())
TITLES = list(DOCUMENTS)
VERSION = sha256(json.dumps([DOCUMENTS, LINKS, EXAMPLES, REVISION]).encode()).hexdigest()
INDEX = Path(__file__).with_name("taskboard.npz")


def vectors():
    with np.load(INDEX, allow_pickle=False) as data:
        if data["version"].item() != VERSION:
            raise ValueError("Rebuild the TaskBoard snapshot.")
        return data["vectors"]


if __name__ == "__main__":
    from app.services.minilm import load_minilm

    matrix = load_minilm().encode(TEXTS + list(EXAMPLES))
    np.savez_compressed(INDEX, version=VERSION, vectors=np.asarray(matrix, dtype=np.float32))
