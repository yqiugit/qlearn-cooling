#%%
#Open Data File

import importlib
import json
import matplotlib.pyplot as plt
import numpy as np
import metrics
importlib.reload(metrics)

file_name = "test_policy_results.json"
file = open(file_name, 'r')

data = json.load(file)

# %% 
# Extract and Plot Data

for i, episode in enumerate(data, start=1):
    temp = episode.get("temperatures", [])
    
    # Use 'i' for the label instead of the internal key
    plt.plot(temp, label=f'Episode {i}', alpha=0.7)

plt.title("Temperature Over Time")
plt.xlabel("Time Step")
plt.ylabel("Temperature")

# Add the legend
plt.legend(title="Episodes", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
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

for i in range(len(data)):
    # 1. Add the 'label' argument here
    plt.hist(data[i]['temperatures'], bins=30, alpha=0.5, label=f'Episode {i+1}')

plt.xlabel("Temperature")
plt.ylabel("Frequency")
plt.title("Distribution of Sample Data")

# 2. Call legend() to make the labels appear
plt.legend(title="Episodes", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()


# %%

cpk = metrics.cpk(data, MAX_REC, MIN_REC)

avg_cpk = np.mean(cpk)

print(cpk)
print(avg_cpk)

# %%




