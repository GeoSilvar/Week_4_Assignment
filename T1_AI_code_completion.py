# Manual

def sort_dict_list_manual(data, key, reverse=False, missing_value_handling='last'):
    """
    Sorts a list of dictionaries by a specific key, with handling for missing keys.

    Args:
        data: List of dictionaries to sort.
        key: The key to sort by.
        reverse: If True, sort in descending order.
        missing_value_handling: 'first', 'last', or 'error'. Determines where dicts with missing keys are placed.
    """
    if not data:
        return []
    
    def get_sort_value(item):
        if key not in item:
            if missing_value_handling == 'error':
                raise KeyError(f"Key '{key}' not found in one or more dictionaries.")
            # Return a value that sorts to the beginning or end
            return float('-inf') if missing_value_handling == 'first' else float('inf')
        return item[key]
    
    return sorted(data, key=get_sort_value, reverse=reverse)

# AI Sugeted

def sort_dict_list(data, key):
    """Sort a list of dictionaries by a specific key."""
    return sorted(data, key=lambda x: x[key])


    