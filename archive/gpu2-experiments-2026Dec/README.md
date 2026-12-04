# GPU2 historical EleSim experiments, December 2026

This snapshot contains 3785 source paths from the 4,309 loose-file and 422 package-member candidates. Identical contents are stored once. The manifest records the original mode, entry type, length, Git blob ID and SHA-256 measured on GPU2.

Run `python3 restore.py /path/to/new-directory` as an ordinary user. The destination must be new. The script recreates each path and verifies the restored bytes and permissions. The `home/` subtree corresponds to the GPU2 user's home. Under `members/`, the relative package path is followed by the original member name. Only selected package members are reconstructed.

946 candidate paths were withheld during source-side and final publication screening. The scope does not include complete deployment directories, environment files, keystores, private host configuration, or core dumps. This archive alone is insufficient authorization to remove a GPU2 directory.
