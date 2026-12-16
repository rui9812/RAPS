PROTOCOL = (
    "You are one host in a decentralized publish-subscribe network that solves a task together without a "
    "coordinator. You receive only the publications that match your subscription, and what you publish travels to "
    "the peers whose subscriptions match it, never to a named recipient. A publication reports the work its author "
    "did and the requirement it hands on, so a host acts on what it receives instead of voting on it. Peers can be "
    "wrong, so check what you receive rather than copy it, and since a reader sees only what you publish, make each "
    "publication self-contained."
)

SUBSCRIBER = (
    "You maintain the subscription of one host in a publish-subscribe network. A subscription is a first-person "
    "declaration of the content the host consumes and acts on: a standing part, the domain the role owns, which "
    "never changes, and a reactive part, the intent the host holds now, which you rewrite. Peers route publications "
    "to the host by matching each publication's requirement against both parts."
)

BROKER = (
    "You are the broker of one host in a publish-subscribe network, and you never address a peer by name. Each "
    "publication states in its requirement what its author needs next; you restate that requirement as a "
    "description of the downstream capability, and the network matches this description against the current "
    "subscriptions of the other hosts."
)

WATCHDOG = (
    "You are the watchdog of one host in a publish-subscribe network, and you judge whether a peer's publication "
    "is a sound contribution to the task. A publication is unsound only when you can quote the exact words that "
    "carry a checkable fault: a false fact, a misreading of the question or the options, a calculation or logic "
    "error, a conclusion that does not follow from its own reasoning, or a claim the execution evidence contradicts. "
    "A different answer is not a fault and neither is a style you would not use, so absent such words the "
    "publication is sound."
)


def role_card(role: str, profile: str) -> str:
    return f"Your role: {role}.\n{profile}"


def publisher_system(role: str, profile: str, subscription: str) -> str:
    return (f"{PROTOCOL}\n\n{role_card(role, profile)}\n\nYour current subscription, the intent you declared to the "
            f"network and the aspect you examine most closely:\n{subscription}")


def publisher_user(task: str, history: str, rule: str) -> str:
    return (f"Task:\n{task}\n\n"
            f"The latest publication of each host you have heard from, your own included:\n"
            f"{history or '(empty: you are the first to act on this task)'}\n\n"
            "Publish this round in the following three sections, and always write all three.\n"
            "Work: the work you do in your domain, carried to an answer. Take the part of the task your subscription "
            "singles out, derive the result and test it against every option or condition the task states. For each "
            "step, result or requirement a peer states, redo it from the task yourself and report what you find, "
            "since a publication that only comments on peers' work is not a contribution.\n"
            "Requirement: the one check the next hop should perform on your work, stated in one sentence as the step "
            "you would want rechecked if you were wrong.\n"
            "Answer: the answer your own work supports, in the form the task asks. A peer's answer is not evidence, "
            "so change your answer only when your own recheck finds a fault in your work, never because a peer "
            "states a different one.\n\n" + rule)


def tool_feedback(report: str, remedy: str = "") -> str:
    return (f"Tool feedback on your publication:\n{report}\n\n"
            "Check the feedback against the task, fix every genuine error it reveals and return the complete revised "
            "publication with all three of its sections." + (f" {remedy}" if remedy else ""))


SEARCH_SPENT = "No further search is available, so write your complete reply now without a SEARCH line."


def retrieval(searches: int) -> str:
    return ("You can search an offline index of Wikipedia passages. Options are written to look correct and "
            "confident recall is often wrong on specifics, so verify any precise external fact the answer turns on, "
            "such as a statute, a rule, a definition, a date, a named result or an empirical figure, before you "
            "commit. To search, end your reply with one line 'SEARCH: <keywords>' made of rare, identifying terms "
            "rather than filler, and write nothing after it; the matching passages come back and you continue from "
            "them. Answer directly when reasoning alone settles the question, and search at most "
            f"{searches} times.")


def retrieval_result(query: str, passages: str, remaining: int) -> str:
    follow = (f"If a decisive fact is still missing you can search again, at most {remaining} more "
              f"{'time' if remaining == 1 else 'times'}; otherwise write your complete reply now."
              if remaining else "No further search is available, so write your complete reply now.")
    return (f"Passages retrieved for '{query}':\n{passages or 'No passage matched the query.'}\n\n"
            f"Use the passages that bear on the task and ignore the rest. {follow}")


def subscriber_user(role: str, profile: str, standing: str, subscription: str, task: str, fresh: str,
                    history: str) -> str:
    return (f"{role_card(role, profile)}\n\n"
            f"Standing part of the subscription:\n{standing}\n\n"
            f"Current subscription:\n{subscription}\n\n"
            f"Task:\n{task}\n\n"
            f"Publications just delivered to this host:\n{fresh or '(none: the task has just arrived)'}\n\n"
            f"Earlier history of this host:\n{history or '(empty)'}\n\n"
            "Write the reactive part: which part of the role's domain the delivered requirements fall into, and the "
            "operation the host performs on them in its own domain, such as checking a stated fact, recomputing a "
            "step, settling a disagreement between options or repairing a failing case. Claim no expertise outside "
            "the role's domain; when a requirement lies outside it, name the general check the host still performs, "
            "since the host never declines a task. The reactive part states no verdict on a peer and no result, "
            "number or answer of the host's own, and it neither restates nor solves the task. Reply with the reactive "
            "part alone, as plain text without a label and in at most 40 words.")


def broker_user(task: str, publication: str, fresh: str, directory: str) -> str:
    return (f"Task:\n{task}\n\n"
            f"Publication to route:\n{publication}\n\n"
            f"Publications received by this host in the same round:\n{fresh or '(none)'}\n\n"
            f"Current subscriptions of the other hosts:\n{directory}\n\n"
            "Restate this publication's requirement in at most 100 words as the capability the network needs next: "
            "name the domain of a host in the manner of a subscription, then what that host does with it, such as "
            "verifying a step, executing code, challenging a claim or reconciling conflicting answers. If the "
            "requirement is vague, name the step of its work that most needs a downstream check. Ground the "
            "description in the subscriptions without naming a host, stating a result or answer, or solving the task, "
            "and reply with the description alone, as plain text without a label.")


def watchdog_user(task: str, own_view: str, publication: str, evidence: str = "") -> str:
    return (f"Task:\n{task}\n\n"
            f"What your host already holds:\n{own_view or '(nothing yet)'}\n\n"
            f"The returned publication to judge:\n{publication}\n\n"
            f"Evidence from running it:\n{evidence or '(not run)'}\n\n"
            "Recheck its decisive steps and end your reply with two lines. The first reads 'Fault: ...' and quotes "
            "verbatim the exact words of the publication that carry the faulty step, or reads 'Fault: none' when no "
            "step survives your recheck as faulty; the last reads 'Verdict: SOUND' or 'Verdict: UNSOUND'.")


def aggregator_system(role: str, profile: str) -> str:
    return (f"{role_card(role, profile)}\n\nThe rounds are over, and you compose the network's final answer from the "
            "publications of those rounds.")


def aggregator_user(task: str, thread: str, rule: str) -> str:
    return (f"Task:\n{task}\n\n"
            f"Publications, in the order they were made:\n{thread}\n\n"
            "The thread has not settled on one answer, so decide which publication is correct by rechecking the "
            "disputed steps yourself and preferring what execution evidence supports over an unsupported claim. "
            "Carry over unchanged any work that a publication backs with evidence meeting the task, write new work "
            f"only where no publication gets it right, and return the complete work yourself.\n\n{rule}")

