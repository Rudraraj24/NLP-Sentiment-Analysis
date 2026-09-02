"""Generates sample_budget_tweets.csv.

The tweets originally scraped for this project were lost, so this script
builds a small synthetic dataset from templates covering real Union Budget
2023 discussion themes, purely so the analysis notebook is reproducible
end-to-end. Swap this out for a real scraped dataset when you have one.
"""

import pandas as pd
import random

random.seed(42)

# Clearly-synthetic, template-generated sample tweets about Union Budget 2023-24
# Built to mirror real public discourse themes (tax slabs, capex, agriculture,
# fiscal deficit, subsidies, MSMEs, etc.) since the original scraped dataset
# used in this project was lost. See README for details.

topics = [
    "the new income tax slabs", "the capex push for infrastructure",
    "the agriculture credit target", "the fiscal deficit target",
    "the railway budget allocation", "the MSME credit guarantee scheme",
    "the green hydrogen mission funding", "the customs duty changes",
    "the senior citizen savings scheme limit", "the startup tax relief",
    "the education sector allocation", "the healthcare budget",
    "the PM Awas Yojana outlay", "the subsidy cuts on fertilizers",
    "the digital economy push", "the women entrepreneurship scheme",
    "the corporate tax structure", "the disinvestment target",
    "the defence budget hike", "the skill development mission",
]

positive_templates = [
    "Really happy to see {t} in this year's budget, a step in the right direction. #UnionBudget2023",
    "{t} looks like a genuine game changer for the middle class. Well done FM! #Budget2023",
    "Loving {t} — this will boost growth and create jobs. #UnionBudget",
    "{t} is exactly what the economy needed right now. Great budget overall.",
    "Kudos to the government for {t}, this shows real long-term thinking. #Budget2023India",
    "{t} will genuinely help small businesses recover and grow. Positive move!",
    "Finally some relief with {t}, taxpayers will be pleased this year.",
    "{t} is a smart, forward-looking move. Confidence in the economy is rising.",
]

negative_templates = [
    "Not convinced at all by {t}, feels like more of the same old promises. #UnionBudget2023",
    "{t} is disappointing, common people will bear the brunt again. #Budget2023",
    "Another budget where {t} ignores ground realities. Frustrating to watch.",
    "{t} does nothing for the middle class, honestly a letdown this year.",
    "Angry about {t} — inflation is already high and this doesn't help at all.",
    "{t} feels rushed and poorly thought out. Expected much better.",
    "Still no clarity on {t}, government keeps dodging the real issues.",
    "{t} is a missed opportunity, small farmers/traders will suffer.",
]

neutral_templates = [
    "Government has announced {t} as part of this year's Union Budget.",
    "Here's a quick summary of {t} from today's budget speech. #Budget2023",
    "FM Nirmala Sitharaman spoke about {t} during the budget session today.",
    "{t} was one of the key highlights mentioned in the budget presentation.",
    "Analysts are still reviewing the details of {t} announced today.",
    "Budget 2023: details on {t} released by the finance ministry.",
    "Watching the debate in parliament on {t} right now.",
    "Full breakdown of {t} available in the budget documents.",
]

rows = []
for _ in range(260):
    t = random.choice(topics)
    bucket = random.choices(["pos", "neg", "neu"], weights=[0.4, 0.32, 0.28])[0]
    if bucket == "pos":
        text = random.choice(positive_templates).format(t=t)
    elif bucket == "neg":
        text = random.choice(negative_templates).format(t=t)
    else:
        text = random.choice(neutral_templates).format(t=t)
    rows.append(text)

df = pd.DataFrame({"tweets": rows})
df = df.drop_duplicates().reset_index(drop=True)
df.to_csv("/home/claude/build/sample_budget_tweets.csv", index=False)
print(df.shape)
print(df.head(10).to_string())
