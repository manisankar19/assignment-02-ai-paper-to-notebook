import re

with open('api/index.py', 'r') as f:
    lines = f.readlines()

new_lines = []
skip = False
for line in lines:
    if "def clean_and_validate_cell" in line:
        skip = True
    if skip and "def cleanup_files" in line:
        skip = False
    
    if not skip:
        new_lines.append(line)

with open('api/index.py', 'w') as f:
    f.writelines(new_lines)
