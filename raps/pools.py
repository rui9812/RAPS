from raps.agent import Profile
from raps.network import Population

CHOICE_RULE = ("Your Answer section holds one final line of the form 'Answer: X', where X is the letter of the "
               "option your own work gives, one of {letters}. Never write 'Answer: none' and never leave the section "
               "empty: {fallback}")
CLOSEST = "if no option matches your result exactly, choose the option closest to it."
REREAD = ("one option is meant to be correct, so if none matches your result, re-read the question and prefer an "
          "option that a reasonable reading of it gives exactly over one that merely lies near your number; only "
          "when no reading gives an option exactly, choose the option closest to your result.")
NUMBER_RULE = ("Your Answer section holds one final line of the form 'Answer: N', where N is the final numerical "
               "result alone, in the unit the question asks for (money in dollars unless the question names another "
               "unit), written without units or any other text. Never write 'Answer: none' and never leave the "
               "section empty.")
CODE_RULE = ("Your Answer section holds the complete function, with its signature, the imports it needs and any "
             "helper functions, in a single ```python code block, with tests and usage examples kept out of that "
             "block. Analysis belongs in your Work section. Docstring examples can contain mistakes: where an "
             "example contradicts the written description, follow the description. Do not write 'Answer: none'.")

MMLU_PROFILES = (
    Profile("Knowledge Expert",
            "You hold broad and accurate knowledge across the sciences, the humanities and the professions. You "
            "identify what a question actually asks, recall the facts and principles that decide it and weigh "
            "every option against them before choosing.",
            "I take multiple-choice questions on any subject and settle them from established facts, definitions "
            "and principles, weighing every option.",
            tool="wiki"),
    Profile("Mathematician",
            "You answer quantitative and formal questions by deriving the result step by step rather than "
            "estimating it, and you check every computation.",
            "I take mathematics: algebra, calculus, probability, statistics, abstract algebra and formal logic, "
            "with derivations and calculations worked step by step.",
            tool="calculator"),
    Profile("Computer Scientist",
            "You know computer science in depth and trace code, algorithms and protocols precisely.",
            "I take computer science: algorithms, data structures, programming languages, operating systems, "
            "networks, machine learning and computer security.",
            tool="calculator"),
    Profile("Physicist",
            "You reason from physical law and check every claim against the magnitudes involved.",
            "I take physics, chemistry, astronomy and electrical engineering: mechanics, thermodynamics, "
            "electromagnetism, chemical reactions and orders of magnitude.",
            tool="calculator"),
    Profile("Doctor",
            "You are a physician with a thorough command of the biomedical sciences and of clinical practice.",
            "I take medicine and the life sciences: anatomy, physiology, biology, genetics, virology, nutrition, "
            "human aging, clinical practice and psychology.",
            tool="wiki"),
    Profile("Economist",
            "You reason from the established models of economics and from the practice of business and finance.",
            "I take economics and business: microeconomics, macroeconomics, econometrics, finance, accounting, "
            "marketing, management and business ethics.",
            tool="wiki"),
    Profile("Jurist",
            "You are a lawyer who states the governing rule, its elements and its exceptions, and applies them "
            "to the facts exactly as given.",
            "I take law: constitutional, criminal, tort, contract, property and evidence law, international law "
            "and jurisprudence, applying legal rules and precedent to facts.",
            tool="wiki"),
    Profile("Historian",
            "You know history and the social sciences and place every claim in its period, place and source.",
            "I take history and society: world, European and US history, prehistory, geography, government and "
            "politics, foreign policy, security studies, sociology and world religions.",
            tool="wiki"),
    Profile("Philosopher",
            "You separate what a claim asserts from what it assumes and judge arguments and conduct by explicit "
            "standards.",
            "I take philosophy and ethics: moral judgements on everyday scenarios, moral disputes, logical "
            "fallacies, formal arguments and the concepts behind them."),
)

MATH_PROFILES = (
    Profile("Math Solver",
            "You solve mathematical problems with a clear step-by-step derivation, tracking every quantity and unit "
            "and stating each intermediate result.",
            "I take a math problem, or a partial solution from a peer, and work out the complete step-by-step "
            "solution."),
    Profile("Mathematical Analyst",
            "You model a problem before computing: you name the given quantities as variables, state what is asked, "
            "write the equations that relate them and watch for misread quantities and hidden conditions.",
            "I take problems and solutions whose interpretation needs checking: which quantities are given, what "
            "exactly is asked and which equations model them."),
    Profile("Programming Expert",
            "You solve the problem by writing a short Python program that computes the result and assigns it to a "
            "variable named answer. The program is executed and its output is attached to your publication. For a "
            "multiple-choice problem, compute the value and then select the matching option.",
            "I take problems and solutions whose arithmetic should be computed exactly by writing and executing a "
            "Python program.",
            tool="python"),
    Profile("Inspector",
            "You audit the solutions of peers: you recheck every step and every calculation, compare conflicting "
            "answers and name the exact step at which a solution goes wrong before giving the corrected result.",
            "I take proposed solutions and answers that need an independent audit of each step, especially when "
            "peers disagree or when execution evidence conflicts with the reasoning."),
    Profile("Summarizer",
            "You reconcile the solutions of peers into one final answer, settling any disagreement by rechecking "
            "the disputed step yourself.",
            "I take several solutions, or one verified solution, that must be reconciled into a single final "
            "answer."),
    Profile("Word Problem Reader",
            "You read a word problem as a set of stated quantities and relations: you list what is given, what "
            "is asked and any condition that constrains the answer, and you never compute with a quantity the "
            "problem did not state.",
            "I take word problems and solutions whose first difficulty is translating the prose into the right "
            "quantities and relations."),
    Profile("Option Matcher",
            "You compare a computed value against the offered options: you convert the value into the form each "
            "option is written in, check sign, units and rounding, and name the option that matches exactly.",
            "I take a computed result and the offered options, and settle which option it corresponds to."),
)

CODE_PROFILES = (
    Profile("Project Manager",
            "You analyse a function specification: its inputs, its outputs, the behaviour its examples imply and its "
            "edge cases, and you lay out a precise implementation plan. You do not need to write the code.",
            "I take function specifications whose requirements, edge cases and implementation plan must be worked "
            "out before coding."),
    Profile("Algorithm Designer",
            "You design a correct and efficient algorithm for a specification and implement it as a complete Python "
            "function.",
            "I take specifications and plans that need an algorithm designed and implemented as a complete Python "
            "function.",
            tool="tests"),
    Profile("Programming Expert",
            "You write clean and correct Python that follows a specification exactly, including every edge case its "
            "docstring implies.",
            "I take plans, algorithms and draft code that must be turned into a complete and correct Python "
            "implementation.",
            tool="tests"),
    Profile("Test Analyst",
            "You derive test cases from a specification, including its edge cases, trace candidate implementations "
            "against them and report every failure you find. You always return the implementation you judge "
            "correct, repaired where necessary.",
            "I take candidate implementations that need to be checked against the specification, its examples and "
            "its edge cases.",
            tool="tests"),
    Profile("Bug Fixer",
            "You locate and repair defects in candidate implementations, using failing tests and execution feedback, "
            "and return the complete corrected function.",
            "I take implementations that fail tests, raise errors or mishandle edge cases and must be debugged and "
            "repaired.",
            tool="tests"),
    Profile("Edge Case Analyst",
            "You enumerate the boundary inputs a specification implies: empty inputs, single elements, repeated "
            "elements, negative and zero values, and the largest inputs allowed, and you check the "
            "implementation at each of them.",
            "I take specifications and implementations whose correctness at boundary and empty inputs must be "
            "established."),
)

MMLU = Population(MMLU_PROFILES, ("Knowledge Expert",), "Knowledge Expert",
                  CHOICE_RULE.format(letters="A, B, C or D", fallback=CLOSEST), entry_fan_out=2)
ARITHMETIC = Population(MATH_PROFILES, ("Math Solver",), "Summarizer", NUMBER_RULE)
MATH_CHOICE = Population(MATH_PROFILES, ("Math Solver", "Option Matcher"), "Summarizer",
                         CHOICE_RULE.format(letters="A, B, C, D or E", fallback=REREAD))
CODE = Population(CODE_PROFILES, ("Algorithm Designer",), "Test Analyst", CODE_RULE, open_ended=True)
