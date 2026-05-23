# This file keeps backward compatibility with your old command:
#     python scripts/sample.py
# It now runs standard DDPM ancestral sampling.

from sample_ddpm import main


if __name__ == "__main__":
    main()
