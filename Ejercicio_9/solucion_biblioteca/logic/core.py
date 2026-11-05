"""Motor sencillo de inferencia para cláusulas definidas."""

from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple[str, ...] = ()

    def __str__(self):
        return self.predicate if not self.args else f"{self.predicate}({', '.join(self.args)})"


@dataclass(frozen=True)
class Rule:
    rule_id: str
    premises: tuple[Atom, ...]
    head: Atom


@dataclass
class KnowledgeBase:
    facts: list[Atom]
    rules: list[Rule]


@dataclass
class Result:
    proved: bool
    substitution: dict[str, str] | None
    inferred: list[Atom] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)


def is_variable(term: str) -> bool:
    return bool(term) and term[0].islower()


def parse_atom(source: str) -> Atom:
    source = source.strip()
    match = re.fullmatch(r"([A-Za-z_]\w*)\s*(?:\((.*)\))?", source)
    if not match:
        raise ValueError(f"Átomo no válido: {source!r}")
    predicate, raw_args = match.groups()
    args = () if raw_args is None or not raw_args.strip() else tuple(
        part.strip() for part in raw_args.split(",")
    )
    if any(not arg for arg in args):
        raise ValueError(f"Argumento vacío en: {source!r}")
    return Atom(predicate, args)


def apply_term(term: str, subst: dict[str, str]) -> str:
    visited = set()
    while is_variable(term) and term in subst and term not in visited:
        visited.add(term)
        term = subst[term]
    return term


def apply_atom(atom: Atom, subst: dict[str, str]) -> Atom:
    return Atom(atom.predicate, tuple(apply_term(a, subst) for a in atom.args))


def unify(left, right, subst=None):
    """Intenta unificar dos átomos o términos; devuelve sustitución o None."""
    subst = {} if subst is None else dict(subst)

    if isinstance(left, Atom) and isinstance(right, Atom):
        if left.predicate != right.predicate or len(left.args) != len(right.args):
            return None
        for a, b in zip(left.args, right.args):
            subst = unify(a, b, subst)
            if subst is None:
                return None
        return subst

    if isinstance(left, Atom) or isinstance(right, Atom):
        return None

    left = apply_term(left, subst)
    right = apply_term(right, subst)
    if left == right:
        return subst
    if is_variable(left):
        subst[left] = right
        return subst
    if is_variable(right):
        subst[right] = left
        return subst
    return None


def standardize(rule: Rule, number: int) -> Rule:
    """Renombra variables para que cada uso de una regla sea independiente."""
    names = {}

    def rename(atom):
        args = []
        for term in atom.args:
            if is_variable(term):
                names.setdefault(term, f"{term}_{number}")
                args.append(names[term])
            else:
                args.append(term)
        return Atom(atom.predicate, tuple(args))

    return Rule(rule.rule_id, tuple(rename(p) for p in rule.premises), rename(rule.head))


def satisfy_all(premises, facts, initial_subst):
    """Encuentra todas las sustituciones que satisfacen las premisas en orden."""
    if not premises:
        return [initial_subst]

    first, rest = premises[0], premises[1:]
    answers = []
    goal = apply_atom(first, initial_subst)

    for fact in facts:  # conserva el orden original de los hechos
        theta = unify(goal, fact, initial_subst)
        if theta is not None:
            answers.extend(satisfy_all(rest, facts, theta))
    return answers


def forward_chain(kb: KnowledgeBase, query: Atom) -> Result:
    """Deriva todas las consecuencias hasta alcanzar un punto fijo."""
    facts = list(kb.facts)
    inferred = []
    trace = [f"Hechos iniciales: {', '.join(map(str, facts))}", f"Consulta: {query}"]
    counter = 0
    round_number = 1

    while True:
        # Todas las reglas de esta ronda consultan únicamente esta fotografía.
        facts_at_start = list(facts)
        new_this_round = []
        trace.append(f"\nRonda {round_number}")

        for rule in kb.rules:
            counter += 1
            fresh_rule = standardize(rule, counter)
            substitutions = satisfy_all(fresh_rule.premises, facts_at_start, {})

            for theta in substitutions:
                conclusion = apply_atom(fresh_rule.head, theta)
                if conclusion not in facts and conclusion not in new_this_round:
                    new_this_round.append(conclusion)
                    inferred.append(conclusion)
                    trace.append(
                        f"  {rule.rule_id} con {theta} -> {conclusion}"
                    )

        if not new_this_round:
            trace.append("  No se obtuvieron hechos nuevos; termina el algoritmo.")
            break

        facts.extend(new_this_round)
        round_number += 1

    answer = None
    for fact in facts:
        answer = unify(query, fact, {})
        if answer is not None:
            break

    trace.append(f"\nConsulta {query}: {'PROBADA' if answer is not None else 'NO PROBADA'}")
    return Result(answer is not None, answer, inferred, trace)


def backward_chain(kb: KnowledgeBase, query: Atom) -> Result:
    """Demuestra solo la meta solicitada, sin agregar hechos a la base."""
    trace = [f"Consulta: {query}"]
    counter = 0
    goals_seen = []

    def bc_or(goal, subst, depth, stack):
        nonlocal counter
        goal = apply_atom(goal, subst)
        indent = "  " * depth
        key = str(goal)

        if key in stack:
            trace.append(f"{indent}CICLO: {goal} ya está en la pila; se corta este camino.")
            return None

        goals_seen.append(goal)
        trace.append(f"{indent}Meta: {goal}")

        # Primero se buscan hechos, respetando su orden.
        for fact in kb.facts:
            theta = unify(goal, fact, subst)
            if theta is not None:
                trace.append(f"{indent}  Hecho encontrado: {fact}")
                return theta

        # Después se prueban las reglas, también en el orden de la base.
        for rule in kb.rules:
            counter += 1
            fresh_rule = standardize(rule, counter)
            theta = unify(goal, fresh_rule.head, subst)
            if theta is None:
                continue

            trace.append(f"{indent}  Se intenta {rule.rule_id}: {rule.head}")
            answer = bc_and(
                fresh_rule.premises, theta, depth + 1, stack + (key,)
            )
            if answer is not None:
                return answer
            trace.append(f"{indent}  {rule.rule_id} no pudo demostrar {goal}.")

        trace.append(f"{indent}FALLO: no se pudo demostrar {goal}.")
        return None

    def bc_and(premises, subst, depth, stack):
        if not premises:
            return subst
        first, rest = premises[0], premises[1:]
        theta = bc_or(first, subst, depth, stack)
        if theta is None:
            return None
        return bc_and(rest, theta, depth, stack)

    answer = bc_or(query, {}, 0, ())
    trace.append(f"\nConsulta {query}: {'PROBADA' if answer is not None else 'NO PROBADA'}")
    # No se agregan inferencias: se reportan las metas visitadas como evidencia de la traza.
    return Result(answer is not None, answer, [], trace)
