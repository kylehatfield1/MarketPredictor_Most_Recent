# -*- coding: utf-8 -*-
"""
Created on Sat May  2 13:51:18 2020

@author: Kyle Hatfield
"""
from pathlib import Path

def ensure_path_exists(path):
    path_obj = Path(path)
    if not path_obj.exists():
        path_obj.mkdir(parents=True, exist_ok=True)
        
        
def check_all_paths_exist(paths):
    for path in paths:
        ensure_path_exists(path)


DataDirctory = "Data"
TradeDataDirectory = DataDirctory + "/TradeData"
rawTradeDataDirectory = TradeDataDirectory + "/_raw"
parsedTradeDataDirectory = TradeDataDirectory + "/parsed"
quantumDataDirectory = DataDirctory + "/QuantumData"
trainingDirectory = DataDirctory + "/Training"