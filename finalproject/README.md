The chosen dataset is about concrete compressive strength. With a regression, the goal is to calculate the compressive strength in MPa based on its age and composition.
It has 8 features:
Cement: amount of cement
Blast Furnace slag: Amount of slag in the composite from the furnace
Fly ash: amount of ash
Water: Amount of water
Superpasticizer: How much of a chemical admixture is present
Coarse aggregate: Amount of large aggregate present
Fine Aggregate: Amount of small aggregate
Age: Curing time of concrete in days

The end calculation should give compressive strength in MPa

For civil engineering purposes, predicting how strong cement will be in compression is a very important detail when considering materials for a project. Concrete is meant to be strong in compression, but it can vary based on the above parameters. With projects that need to withstand strong compressive forces like bridges or buildings, the foundational material concrete needs to be well-chosen based on its most important quality: Compressive Strength.

To obtain the dataset, you can run the commands in python:

pip install ucimlrepo
from ucimlrepo import fetch_repo
concrete = fetch_ucirepo(id=165)
X = concrete.data.features
y = concrete.data.targets

https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

