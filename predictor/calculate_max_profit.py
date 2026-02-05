# -*- coding: utf-8 -*-
"""
Created on Fri Sep 20 11:05:06 2024

@author: Kyle
"""

import AttributeTables as tables

def calculate_max_profit(intervals):
    fee = 0.004
    tolerance = 0.45
    
    for interval in intervals:
        current_prices_test = tables.LoadCurrentPrices(interval)
        current_price_changes_test = tables.LoadCurrentPriceChanges(interval)
        USD = 1000
        BTC = 0
        total_fees = 0
        print(f'\nInterval: {interval} minutes')
        #print(f'Length current_prices_test: {len(current_prices_test)}')
        for i in range(1, len(current_prices_test)):
            current_price = current_prices_test[i - 1]
            price_change = current_price_changes_test[i]
            if price_change >= tolerance and USD > 0:
                fee_amount_usd = USD * fee
                total_fees += fee_amount_usd
                net_USD = USD - fee_amount_usd
                btc_to_buy = net_USD / current_price
                BTC += btc_to_buy
                USD = 0
                #print('Buy')
            
            elif price_change <= -tolerance and BTC > 0:
                gross_USD_received = BTC * current_price
                fee_amount_usd = gross_USD_received * fee
                total_fees += fee_amount_usd
                net_USD_received = gross_USD_received - fee_amount_usd
                USD += net_USD_received
                BTC = 0
                #print('Sell')
            
            #else:
                #print('Do nothing')
            #print(f'Current price: ${current_price}')
            #print(f'Next price: ${next_price}')
            #print(f'Price change: {price_change}')
            #print(f'Holdings: ${USD}, {BTC} btc')
                
        final_value = USD + BTC * current_prices_test[-1]
        
        print(f'Final value: ${final_value}')
        print(f'Total fees: ${total_fees}\n')
        
        
        
        