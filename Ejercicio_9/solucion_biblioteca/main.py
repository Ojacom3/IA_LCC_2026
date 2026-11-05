"""Ejecuta las seis pruebas solicitadas para la biblioteca."""

from pathlib import Path
import yaml

from logic.core import KnowledgeBase, Rule, parse_atom, forward_chain, backward_chain


BASE_DIR = Path(__file__).resolve().parent
KB_FILE = BASE_DIR / "biblioteca.yaml"


def load_kb(path=KB_FILE):
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)

    facts = [parse_atom(item) for item in data["facts"]]
    rules = [
        Rule(
            item["id"],
            tuple(parse_atom(premise) for premise in item.get("if", [])),
            parse_atom(item["then"]),
        )
        for item in data["rules"]
    ]
    return KnowledgeBase(facts, rules)


def print_result(algorithm_name, result):
    print(f"\n{algorithm_name}")
    print("=" * len(algorithm_name))
    for line in result.trace:
        print(line)
    print("Respuesta:", "SÍ" if result.proved else "NO")


def main():
    kb = load_kb()
    queries = [
        "AccesoNoche(Ana)",
        "AccesoNoche(Luis)",
        "AccesoNoche(Marta)",
    ]

    print("BASE DE CONOCIMIENTO: BIBLIOTECA")
    print("Hechos:", ", ".join(map(str, kb.facts)))
    print("Reglas:", ", ".join(rule.rule_id for rule in kb.rules))

    for query_text in queries:
        query = parse_atom(query_text)
        print("\n" + "#" * 72)
        print("CONSULTA:", query)
        print_result("ENCADENAMIENTO HACIA ADELANTE", forward_chain(kb, query))
        print_result("ENCADENAMIENTO HACIA ATRÁS", backward_chain(kb, query))


def test_luis_with_credential():
    """Prueba adicional solicitada en el reporte."""
    kb = load_kb()
    kb.facts.append(parse_atom("TieneCredencial(Luis)"))
    query = parse_atom("AccesoNoche(Luis)")

    print("\n" + "#" * 72)
    print("PRUEBA ADICIONAL: se agrega TieneCredencial(Luis)")
    print_result("ENCADENAMIENTO HACIA ADELANTE", forward_chain(kb, query))
    print_result("ENCADENAMIENTO HACIA ATRÁS", backward_chain(kb, query))


if __name__ == "__main__":
    main()
    test_luis_with_credential()
