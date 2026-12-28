"""Synthetic operational knowledge base. Each chain has five independently sourced facts."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    question: str
    relevant: tuple[str, ...]
    category: str
    split: str


# Each row is one source passage, a directed relation and two single-source queries.
# The first chain is reserved for development. Queries never enter the graph.
CHAINS = {
    "export": [
        ("Report export", "USES", "Amber queue", "Report export sends PDF jobs to the Amber queue.",
         "Which queue handles report export?", "Where are printable reports queued?"),
        ("Amber queue", "DRAINS_TO", "Quartz worker", "The Amber queue delivers pending jobs to the Quartz worker.",
         "What drains the Amber queue?", "Which processor takes work from Amber?"),
        ("Quartz worker", "WRITES", "Cedar bucket", "The Quartz worker stores completed files in the Cedar bucket.",
         "Where does the Quartz worker store files?", "What is the destination for finished Quartz output?"),
        ("Cedar bucket", "OWNED_BY", "Storage team", "The Storage team owns the Cedar bucket.",
         "Who owns the Cedar bucket?", "Who is responsible for Cedar storage?"),
        ("Storage team", "PAGED_VIA", "Beacon", "To reach the Storage team on call, use Beacon.",
         "How do I page the Storage team?", "How can I summon the engineers responsible for storage?"),
    ],
    "search": [
        ("Catalog search", "USES", "Iris index", "Catalog search reads product records from the Iris index.",
         "Which index serves catalog search?", "Where does product lookup get its records?"),
        ("Iris index", "BUILT_BY", "Finch importer", "The Finch importer refreshes the Iris index every fifteen minutes.",
         "How often is the Iris index refreshed?", "What syncs Iris and at what interval?"),
        ("Finch importer", "READS", "Orchid feed", "The Finch importer consumes the Orchid feed in JSON format.",
         "What input does the Finch importer consume?", "Which upstream data stream supplies Finch?"),
        ("Orchid feed", "OWNED_BY", "Inventory team", "The Inventory team maintains the Orchid feed.",
         "Who maintains the Orchid feed?", "Which group looks after Orchid data?"),
        ("Inventory team", "PAGED_VIA", "Radar", "The Inventory team accepts urgent escalations through Radar.",
         "How do I contact the Inventory team urgently?", "Where should an emergency for inventory staff go?"),
    ],
    "alerts": [
        ("Service alerts", "USES", "Indigo queue", "Service alerts enter the Indigo queue before delivery.",
         "Which queue receives service alerts?", "Where are outage notifications buffered?"),
        ("Indigo queue", "DRAINS_TO", "Heron worker", "The Heron worker drains the Indigo queue in batches of fifty.",
         "What is the batch size for the Indigo queue?", "Which consumer picks up Indigo messages?"),
        ("Heron worker", "CALLS", "Echo gateway", "The Heron worker sends messages through the Echo gateway.",
         "Which gateway does the Heron worker call?", "Where does Heron forward its messages?"),
        ("Echo gateway", "OWNED_BY", "Messaging team", "The Messaging team owns the Echo gateway.",
         "Who owns the Echo gateway?", "Who is accountable for Echo delivery infrastructure?"),
        ("Messaging team", "PAGED_VIA", "Lantern", "The Messaging team uses Lantern for after-hours incident calls.",
         "How do I reach the Messaging team after hours?", "Where should overnight messaging incidents be reported?"),
    ],
    "backup": [
        ("Nightly backup", "USES", "Maple scheduler", "The nightly backup starts at midnight UTC under the Maple scheduler.",
         "When does the nightly backup start?", "What schedules the overnight data copy?"),
        ("Maple scheduler", "STARTS", "Otter worker", "The Maple scheduler launches the Otter worker.",
         "What does the Maple scheduler launch?", "Which process gets started by Maple?"),
        ("Otter worker", "WRITES", "Birch vault", "The Otter worker uploads compressed snapshots to the Birch vault.",
         "Where does the Otter worker upload snapshots?", "Where are compressed copies made by Otter kept?"),
        ("Birch vault", "OWNED_BY", "Recovery team", "The Recovery team administers the Birch vault and retains snapshots for 30 days.",
         "How long are snapshots retained in the Birch vault?", "Who looks after Birch and when are old copies removed?"),
        ("Recovery team", "PAGED_VIA", "Signal desk", "For emergency restores contact the Recovery team via Signal desk.",
         "How do I reach the Recovery team?", "Which channel handles urgent restoration requests?"),
    ],
    "usage": [
        ("Usage dashboard", "USES", "Jade cache", "The usage dashboard loads hourly totals from the Jade cache.",
         "Which cache serves the usage dashboard?", "Where does the consumption chart read its hourly counters?"),
        ("Jade cache", "FILLED_BY", "Wren aggregator", "The Wren aggregator populates the Jade cache every five minutes.",
         "How frequently is the Jade cache populated?", "What keeps Jade up to date?"),
        ("Wren aggregator", "READS", "Copper stream", "The Wren aggregator reads events from the Copper stream.",
         "Which stream supplies the Wren aggregator?", "Where does Wren get its event data?"),
        ("Copper stream", "OWNED_BY", "Analytics team", "The Analytics team manages the Copper stream.",
         "Who manages the Copper stream?", "Which engineers are responsible for Copper events?"),
        ("Analytics team", "PAGED_VIA", "Compass", "The Analytics team receives incident reports through Compass.",
         "Where should incidents for the Analytics team be filed?", "How can I report an analytics outage?"),
    ],
}

# Evidence positions are one-based. Empty sets are negative controls.
EXTRA = {
    "export": [
        "Which worker receives report export jobs?", "Where do jobs from Amber end up as files?",
        "Who owns the destination used by Quartz?", "How do I page the owner of Cedar?",
        "Which queue receives PDF jobs and who owns Cedar?", "What drains Amber and how do I reach Storage?",
        "Where does Quartz write and how is Storage paged?",
        "What is the PDF size limit?", "How often does Quartz restart?", "What is the Cedar storage quota?",
    ],
    "search": [
        "Which importer updates the index used for catalog search?", "What feed supplies the process refreshing Iris?",
        "Who maintains the input to Finch?", "How do I escalate to the Orchid maintainer?",
        "Which index serves product lookup and who owns Orchid?", "How often is Iris updated and how is Inventory paged?",
        "What format does Finch read and where does Inventory take escalations?",
        "How many products are indexed?", "What is the Finch retry limit?", "Which region hosts Orchid?",
    ],
    "alerts": [
        "What batch size is used to drain service alerts?", "Which gateway receives messages from the consumer of Indigo?",
        "Which team owns the gateway used by Heron?", "How do I call the Echo owner overnight?",
        "Which queue buffers alerts and who owns Echo?", "How big are Indigo batches and how is Messaging contacted?",
        "Which gateway does Heron call and how is Messaging paged?",
        "What is the maximum alert payload?", "When does Indigo discard expired alerts?", "Does Echo support SMS?",
    ],
    "backup": [
        "Which worker is started by the nightly backup scheduler?", "Where are snapshots from the worker launched by Maple stored?",
        "How long are Otter uploads retained?", "How do I reach the administrator of Birch for a restore?",
        "When do backups start and how long does Birch keep copies?", "What does Maple start and who handles emergency restores?",
        "Where does Otter write and how is Recovery contacted?",
        "What is the restore time guarantee?", "How many replicas does Birch maintain?", "Where is the secondary backup region?",
    ],
    "usage": [
        "How often is the cache behind the usage dashboard refreshed?", "What stream supplies the service filling Jade?",
        "Who owns the input stream for Wren?", "How do I contact the manager of Copper during an incident?",
        "Which cache serves the dashboard and who manages Copper?", "How frequently is Jade refreshed and where are Analytics incidents filed?",
        "Which stream feeds Wren and what is the Analytics reporting channel?",
        "How many dashboard users are active?", "What is the Jade cache capacity?", "What is the Copper event retention period?",
    ],
}


def cases():
    pairs = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 4), (2, 5), (3, 5), (), (), ()]
    for topic, rows in CHAINS.items():
        split = "dev" if topic == "export" else "test"
        for i, row in enumerate(rows, 1):
            for category, question in zip(("direct", "paraphrase"), row[4:], strict=True):
                yield Case(question, (f"{topic}-{i}",), category, split)
        for question, ids in zip(EXTRA[topic], pairs, strict=True):
            category = "negative" if not ids else "multi_hop" if ids[1] == ids[0] + 1 else "cross_document"
            yield Case(question, tuple(f"{topic}-{i}" for i in ids), category, split)
