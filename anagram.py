
from typing import final
from unittest import result


def checkForAnagram(s,t):
    source_hash = {}
    target_hash = {}
    result = []
    for source_element in s:
        if source_element not in source_hash:
            source_hash[source_element] = 1 
        else:
            source_hash[source_element] += 1
    
    for target_element in t:
        if target_element not in target_hash:
            target_hash[target_element] = 1
        else:
            target_hash[target_element] +=1
    
    for s_e in source_hash.items():
        if s_e[0] in target_hash and source_hash[s_e[0]] == target_hash[s_e[0]]:
            result.append(True)
        else:
            result.append(False)
    if sum(result) == len(source_hash):
        return True 
    else: 
        return False
    
source_str = "racecar"
target_str = "carrace"
print(checkForAnagram(source_str,target_str))
