#%%
#Open Data File

import importlib
import json
import matplotlib.pyplot as plt
import metrics
import numpy as np

importlib.reload(metrics)

file_name = "final_10_policy_runs.json"
file = open(file_name, 'r')

data = json.load(file)

# %% 
# Extract and Plot Data
plt.figure(figsize=(12, 5)) # Increased size slightly for better visibility
for i, episode in enumerate(data, start=1):
    temp = episode.get("temperatures", [])
    
    # Use 'i' for the label instead of the internal key
    plt.plot(temp, label=f'Episode {i}', alpha=0.7)

plt.title("Temperature Over Time", fontweight='bold')
plt.xlabel("Time Step", fontweight='bold', fontsize=12)
degrees = "\u2103"
plt.ylabel(f"Temperature {degrees}", fontweight='bold', fontsize=12)
plt.xlim(0, 2500)
# Add the legend
plt.legend(title="Test Episodes", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()

# %%
# COMPUTE RCI

MAX_REC = 30
MIN_REC = 18
MAX_ALLOWED = 45
MIN_ALLOWED = 5

rci_high = metrics.RCI_HIGH(data, MAX_REC, MAX_ALLOWED)
rci_low = metrics.RCI_LOW(data, MIN_REC, MIN_ALLOWED)

print(rci_high)
print(rci_low)

# %%
# Plot the histogram
plt.figure(figsize=(12, 5)) # Increased size slightly for better visibility

for i in range(len(data)):
    # 1. Add the 'label' argument here
    plt.hist(data[i]['temperatures'], bins=30, alpha=0.5, label=f'Episode {i+1}')

degrees = "\u2103"
plt.xlabel(f"Temperature {degrees}", fontweight='bold', fontsize=12)
plt.ylabel("Frequency", fontweight='bold', fontsize=12)
plt.title("Distribution of Temperature Data", fontweight='bold')

# 2. Call legend() to make the labels appear
plt.legend(title="Test Episodes", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()


# %%


cpk = metrics.cpk(data, MAX_REC, MIN_REC)

cpk_mean = np.mean(cpk)
print (cpk_mean)


# %%
