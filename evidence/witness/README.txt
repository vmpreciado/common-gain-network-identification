Eight-day record with a feasible competing graph

The recording directory contains the sufficient summaries for the sign inequalities and the omission mask for one 20-node regular network. The alternatives directory contains the full competing graph and decay factors. Indices displayed in verified.csv use one-based node labels. Row i, column j in the matrix denotes the directed edge from j to i.

From the package root, run
    python3 evidence/witness/verify_witness.py --cache evidence/witness/recordings --graphs evidence/witness/alternatives --output /tmp/verified_edge.csv

An omitted 9-to-20 edge has competitor weight 0.405. The acceptance boundary for each normalized test is one. The recorded summaries suffice to recompute the four ratios and the stability upper bound without simulating the hidden ground truth. A feasible coefficient gives a lower bound on the supremum in the confidence construction.

The file verified-all.csv gives the independently recomputed values for all 198
archived competitors. The source and target columns identify the designated
candidate edge. The strongest_source and strongest_target columns identify a
maximum over all positions in that recording's omission mask. They can differ.
The companion file TCNS_confidence_witnesses.zip contains all 198 sets of output
moments, omission masks, competing matrices, decay factors, and generation code.
With that file next to the extracted source directory, run make verify-all.
SHA-256 of TCNS_confidence_witnesses.zip
7f0159ae62f8b4e1e0492c7d479815b81e6c6ca06954f9723a88d04a6cb9466f
