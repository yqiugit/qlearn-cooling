import numpy as np

def RCI_HIGH(data, MAX_REC, MAX_ALLOWED):

    rci_high = []
    MAX_OVER = MAX_ALLOWED - MAX_REC

    for episodes in data:
        total_over = 0
        rci_eps = 0

        temp = episodes.get("temperatures")
        NUM_MEAS = len(temp)
   
        for i in range(NUM_MEAS):
            if temp[i]> MAX_REC:
                total_over += temp[i] - MAX_REC
        
        rci_eps = (1 - (total_over/(NUM_MEAS*MAX_OVER))) * 100

        rci_high.append(rci_eps)

    return rci_high

def RCI_LOW(data, MIN_REC, MIN_ALLOWED):

    rci_low = []
    MAX_UNDER = MIN_REC - MIN_ALLOWED
    
    for episodes in data:
        total_under_temp = 0
        temp = episodes.get("temperatures")

        NUM_MEAS = len(temp)
        rci_eps = 0
        
        for i in range(NUM_MEAS):
            if temp[i] < MIN_REC:
                total_under_temp += MIN_REC - temp[i]
                
        rci_eps = (1 - (total_under_temp/(NUM_MEAS*MAX_UNDER))) * 100
        
        rci_low.append(rci_eps)

    return rci_low 

def cpk(data, usl, lsl):

    cpks = [] 
    for episodes in data:

        temp = episodes.get("temperatures")
     
        mean = np.mean(temp)
        std_dev = np.std(temp, ddof=1)

        cpu = (usl - mean) / (3 * std_dev)
        cpl = (mean - lsl) / (3 * std_dev)
        cpk = min(cpu, cpl)
        cpk = round(cpk, 4)

        cpks.append(cpk)

    return cpks



