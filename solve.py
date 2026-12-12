from pysat.formula import CNF
from pysat.solvers import Cadical153

cnf = CNF(from_file="constraints.cnf")
with Cadical153(bootstrap_with=cnf.clauses) as s:
    if (s.solve()):
        model = s.get_model()
        with open("values.txt", "w") as f:
            for lit in model:
                f.write(f"{abs(lit)} {1 if lit > 0 else 0}\n")
        print("sat")
    else:
        print("unsat")