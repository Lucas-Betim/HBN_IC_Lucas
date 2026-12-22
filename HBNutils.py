import os
import pandas as pd
from pathlib import Path
import warnings


class MenuCancelled(Exception):
    """Volta ao menu sem tratar cancelamento como erro."""


class Tee:
    """Replica logs dos dois executores sem duplicar a implementacao."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


def list_dataset_files(bases_dir, pattern="Features_BIN_*.csv", include_numeric_variants=False):
    """Separa as bases originais das copias _NUM, sem remover nenhum arquivo."""
    files = sorted(path for path in Path(bases_dir).glob(pattern) if path.is_file())
    if pattern == "Features_BIN_*.csv" and not include_numeric_variants:
        files = [path for path in files if not path.stem.upper().endswith("_NUM")]
    return files


def get_base_name(csv_file: str) -> str:
    """
    Retorna o nome da base sem pasta e sem extensão.
    """
    return os.path.splitext(os.path.basename(csv_file))[0]


def detect_class_column(df: pd.DataFrame) -> str:
    """
    Detecta automaticamente a coluna de classe.

    Prioridade:
    1) nomes comuns: class, target, label, y, output
    2) se não encontrar, usa a última coluna
    """

    if len(df.columns) == 0:
        raise ValueError("Base sem colunas.")
    candidates = [
        "class", "Class", "CLASS",
        "target", "Target", "TARGET",
        "label", "Label", "LABEL",
        "y", "Y",
        "output", "Output", "OUTPUT"
    ]

    for col in candidates:
        if col in df.columns:
            return col

    warnings.warn(f"Alvo nao reconhecido: usando a ultima coluna '{df.columns[-1]}'. "
                  "Informe --class-column para defini-lo explicitamente.", RuntimeWarning)
    return df.columns[-1]


def choose_class_column(csv_file: str) -> str:
    """
    Mostra a coluna detectada automaticamente e permite o usuário confirmar
    ou digitar outro nome.
    """

    df = pd.read_csv(csv_file, nrows=0)
    df.columns = df.columns.str.strip()

    detected = detect_class_column(df)

    print("\nColunas encontradas:")
    for i, col in enumerate(df.columns, start=1):
        marker = "  <-- detectada" if col == detected else ""
        print(f"{i} - {col}{marker}")

    while True:
        resposta = input(f"\nClasse: nome ou numero [ENTER = {detected}; v = voltar]: ").strip()
        if resposta.lower() == "v":
            raise MenuCancelled()
        if not resposta:
            return detected
        if resposta in df.columns:
            return resposta
        if resposta.isdigit() and 1 <= int(resposta) <= len(df.columns):
            return df.columns[int(resposta) - 1]
        print("Classe inexistente. Escolha um nome ou numero da lista.")


def print_section(title: str):
    """
    Imprime cabeçalho padronizado no terminal.
    """

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def escolher_csv_em_pasta(default_folder: str = "bases") -> str:
    """Aceita pasta ou CSV direto; lista pesquisavel sem perder a selecao."""
    project = Path(__file__).resolve().parent
    while True:
        entry = input(f"Pasta ou CSV [ENTER = {default_folder}; v = voltar]: ").strip().strip('"')
        if entry.lower() == "v":
            raise MenuCancelled()
        folder = Path(os.path.expandvars(entry or default_folder)).expanduser()
        if not folder.is_absolute():
            folder = project / folder
        if folder.is_file() and folder.suffix.lower() == ".csv":
            return str(folder)
        if not folder.is_dir():
            print(f"Pasta ou CSV nao encontrado: {folder}")
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
        if not files:
            print(f"Nenhum CSV encontrado em {folder}.")
            continue
        query = ""
        while True:
            matches = [p for p in files if query.casefold() in p.name.casefold()]
            print("\nBases disponiveis:")
            for index, file in enumerate(matches, 1):
                label = " [numerica]" if file.stem.upper().endswith("_NUM") else ""
                print(f"{index} - {file.name}{label}")
            choice = input("Numero ou filtro [ENTER = limpar filtro; 0 = outra pasta; v = voltar]: ").strip()
            if choice.lower() == "v":
                raise MenuCancelled()
            if choice == "0":
                break
            if choice.isdigit():
                if 1 <= int(choice) <= len(matches):
                    return str(matches[int(choice) - 1])
                print("Numero fora da lista. Tente novamente.")
                continue
            query = choice
