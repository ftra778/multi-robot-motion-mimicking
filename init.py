import os

# Write path of directory to avoid relative path confusionz
with open(f"{os.getcwd()}/.repopath", "w") as f:
	f.write(os.getcwd())
print(f"Path initialised to: {os.getcwd()}")
