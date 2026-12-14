r"""NetLogo-Experimente (BehaviorSpace) aus Python starten.

Die Funktionen stammen aus dem Tutorial zu Übung 8 (MEM 2026, NetLogo_Python_Tutorial.ipynb);
dort ist Schritt für Schritt erklärt, wie sie arbeiten. Getestet mit NetLogo 7.0.3 unter Windows.

Verwendung
----------
1. Diese Datei in den Ordner eures Notebooks legen.
2. Importieren:
       from nlogo_utils import experiment_xml, run_experiment
3. NetLogo woanders installiert (oder Mac/Linux)? Dann den Pfad zu NetLogo_Console beim Aufruf
   übergeben: run_experiment(..., netlogo_exec=r"...\NetLogo_Console.exe").

Beispiel (Wolf Sheep Predation aus der Models Library, model = Pfad zur .nlogox-Datei):
    xml = experiment_xml("test", {"model-version": "sheep-wolves-grass"}, ["count sheep", "count wolves"],
                         repetitions=3, timelimit=100)
    df = run_experiment(model, xml, "test")      # schreibt test.xml und test_output.csv in den aktuellen Ordner

Funktionen
----------
nlogo_value        Python-Wert -> Text, wie NetLogo ihn schreibt
experiment_xml     XML-Text für ein BehaviorSpace-Experiment bauen
read_nlogo_output  Tabellen-Ausgabe (--table) einlesen
run_experiment     XML speichern, NetLogo ohne Oberfläche starten, Ergebnis einlesen und prüfen

Benötigt: pandas.
"""
from pathlib import Path
import subprocess
import html
import pandas as pd

# program for starting NetLogo without GUI; change it here if needed or pass it to run_experiment
# (Mac/Linux: "NetLogo_Console" without .exe in the main folder of the installation)
NETLOGO_exec = Path(r"C:\Program Files\NetLogo 7.0.3\NetLogo_Console.exe")


def nlogo_value(value):
    """Converter Python-value -> string mit NetLogo-value

    Parameters
    ----------
    value : bool, str, int or float
        Python value of a NetLogo variable.

    Returns
    -------
    str
        The value as NetLogo writes it: "true"/"false", text in quotation marks, numbers unchanged.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'                      # text needs quotation marks
    return str(value)                            # numbers


def experiment_xml(name, parameter, metrics, repetitions=1, timelimit=None, vary=None, setup="setup", go="go",
                   sequential_run_order=True, run_metrics_every_step=True):
    """Baut den XML-Text für ein BehaviorSpace-Experiment (Format von NetLogo 7).

    Parameters
    ----------
    name : str
        Name des Experiments.
    parameter : dict
        {Variable: Wert}, feste Werte.
    metrics : list of str
        NetLogo-Reporter (wann gemessen wird: siehe run_metrics_every_step).
    repetitions : int, default 1
        Runs pro Parameterkombination.
    timelimit : int or None, default None
        Maximale Anzahl Schritte; None = kein Limit (Modell muss selbst stoppen).
    vary : dict or None, default None
        {Variable: [Wert1, Wert2, ...]}; alle Kombinationen werden gerechnet.
    setup, go : str, default "setup", "go"
        NetLogo-Befehle für setup und go.
    sequential_run_order : bool, default True
        True = alle Wiederholungen einer Kombination direkt hintereinander;
        False = erst jede Kombination einmal, dann die nächste Runde.
    run_metrics_every_step : bool, default True
        True = Metriken in jedem Schritt messen; False = nur am Ende eines Runs.

    Returns
    -------
    str
        XML-Text des Experiments (zum Speichern als Datei, z. B. mit run_experiment).
    """
    values = dict(parameter)
    if vary is not None:
        values.update(vary)               # varied values replace fixed values

    values_xml = ""
    for param, value in values.items():
        vary_list = value if isinstance(value, list) else [value]
        values_xml += f'      <enumeratedValueSet variable="{param}">\n'
        for w in vary_list:
            values_xml += f'        <value value="{html.escape(nlogo_value(w))}"></value>\n'
        values_xml += "      </enumeratedValueSet>\n"

    metrics_xml = ""
    for m in metrics:
        metrics_xml += f"      <metric>{html.escape(m)}</metric>\n"

    if timelimit is None:
        timelimit = 0                    # 0 = no time limit

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<experiments>
  <experiment name="{name}" repetitions="{repetitions}" sequentialRunOrder="{nlogo_value(sequential_run_order)}" runMetricsEveryStep="{nlogo_value(run_metrics_every_step)}" timeLimit="{timelimit}">
    <setup>{html.escape(setup)}</setup>
    <go>{html.escape(go)}</go>
    <metrics>
{metrics_xml}    </metrics>
    <constants>
{values_xml}    </constants>
  </experiment>
</experiments>
"""


def read_nlogo_output(csv_path):
    """Liest die Tabellen-Ausgabe (--table) von BehaviorSpace ein.

    Parameters
    ----------
    csv_path : str or Path
        CSV-Datei, die NetLogo mit --table geschrieben hat.

    Returns
    -------
    pandas.DataFrame
        Spalten: [run number], die gesetzten Variablen, [step], eine Spalte pro Metrik;
        sortiert nach [run number] und [step].
    """
    df = pd.read_csv(csv_path, skiprows=6)    # skip the 6 info lines
    # several runs run in parallel -> rows mixed up -> sort by run and step
    return df.sort_values(["[run number]", "[step]"]).reset_index(drop=True)


def run_experiment(model, xml_text, exp_name, path=".", csv_file=None, netlogo_exec=None):
    """Speichert den XML-Text (aus experiment_xml) als Datei, startet NetLogo headless und gibt die Ergebnisse als DataFrame zurück.

    Parameters
    ----------
    model : str or Path
        Modelldatei (.nlogox oder .nlogo).
    xml_text : str
        XML-Text des Experiments, z. B. aus experiment_xml.
    exp_name : str
        Name des Experiments, derselbe wie im XML-Text. Auch für die Dateinamen
        {exp_name}.xml und {exp_name}_output.csv.
    path : str or Path, default "."
        Ordner für das XML-File und die CSV-Datei; "." = aktueller Ordner (beim Notebook: dessen Ordner).
    csv_file : str, Path or None, default None
        Name der CSV-Datei im Ordner path, falls sie anders heißen soll; None = {exp_name}_output.csv.
    netlogo_exec : str, Path or None, default None
        Pfad zu NetLogo_Console(.exe); None = NETLOGO_exec oben in dieser Datei.

    Returns
    -------
    pandas.DataFrame
        Ergebnistabelle wie bei read_nlogo_output.
    """
    if netlogo_exec is None:
        netlogo_exec = NETLOGO_exec
    if csv_file is None:
        csv_file = f"{exp_name}_output.csv"
    # pass absolute paths to NetLogo (in the tutorial, outpath is already absolute)
    xml_file = (Path(path) / f"{exp_name}.xml").resolve()
    csv_path = (Path(path) / csv_file).resolve()
    xml_file.write_text(xml_text, encoding="utf-8")
    csv_path.unlink(missing_ok=True)          # delete old results

    command = [str(netlogo_exec), "--headless",
               "--model", str(Path(model).resolve()),
               "--setup-file", str(xml_file),
               "--experiment", exp_name,
               "--table", str(csv_path)]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")

    # check: did NetLogo crash?
    if result.returncode != 0:
        raise RuntimeError(f"NetLogo reported an error:\n\n{result.stdout}\n{result.stderr}")

    df = read_nlogo_output(csv_path)

    # check: is the table empty?
    if len(df) == 0:
        raise RuntimeError("The result table is empty. Are all variable names spelled correctly?")

    # check: errors in the output table?
    for column in df.columns:
        if df[column].astype(str).str.contains("Exception").any():
            print(f"Warning: column '{column}' contains error messages instead of values.")

    print(f"{exp_name}: {df['[run number]'].nunique()} run(s) done")
    return df
