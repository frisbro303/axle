import VersoManual
import AxleBook

open Verso.Genre.Manual

def main := manualMain (%doc AxleBook) (config := { htmlDepth := 1 })
