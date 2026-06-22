# ListNode Technical Documentation

A comprehensive guide to singly linked lists in Python, covering the `ListNode` class, traversal patterns, the dummy node technique, and practical utilities.

---

## Table of Contents

1. [Class Definition](#class-definition)
2. [Traversal Patterns](#traversal-patterns)
3. [The Dummy Node Pattern](#the-dummy-node-pattern)
4. [Time and Space Complexity](#time-and-space-complexity)
5. [Utility Functions](#utility-functions)
6. [Common Pitfalls](#common-pitfalls)

---

## Class Definition

The fundamental building block of a singly linked list.

```python
class ListNode:
    """A node in a singly linked list.
    
    Attributes:
        val: The value stored in this node.
        next: Reference to the next node (None if tail).
    """
    
    def __init__(self, val: int = 0, next: 'ListNode' | None = None):
        self.val = val
        self.next = next
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"ListNode({self.val})"
```

### Key Characteristics

- **Value**: Stores arbitrary data (commonly `int` in algorithmic problems)
- **Next Pointer**: Reference to the subsequent node; `None` indicates the tail
- **No Backward Link**: Unlike doubly linked lists, traversal is strictly forward-only
- **Dynamic Size**: Grows and shrinks without reallocation (unlike arrays)

---

## Traversal Patterns

### Basic Traversal

Iterate through the list until reaching the end (`None`).

```python
def traverse(head: ListNode | None) -> None:
    """Visit each node in order."""
    current = head
    while current:
        print(current.val)  # Process node
        current = current.next
```

### Traversal with Index

Track position during iteration.

```python
def traverse_with_index(head: ListNode | None) -> None:
    """Visit each node with its 0-based index."""
    current = head
    index = 0
    while current:
        print(f"Index {index}: {current.val}")
        current = current.next
        index += 1
```

### Find Length

Count nodes without modifying the list.

```python
def get_length(head: ListNode | None) -> int:
    """Return the number of nodes in the list. O(n) time, O(1) space."""
    length = 0
    current = head
    while current:
        length += 1
        current = current.next
    return length
```

### Find Tail

Locate the last node (useful for appending).

```python
def get_tail(head: ListNode | None) -> ListNode | None:
    """Return the last node, or None if empty."""
    if not head:
        return None
    current = head
    while current.next:
        current = current.next
    return current
```

### Two-Pointer Techniques

#### Fast and Slow Pointers (Floyd's)

Detects cycles and finds middle elements.

```python
def find_middle(head: ListNode | None) -> ListNode | None:
    """Return the middle node using slow/fast pointers."""
    slow = fast = head
    while fast and fast.next:
        slow = slow.next      # Moves 1 step
        fast = fast.next.next # Moves 2 steps
    return slow  # When fast hits end, slow is at middle
```

#### Fixed Distance Pointers

Find kth-from-end or implement sliding windows.

```python
def find_kth_from_end(head: ListNode | None, k: int) -> ListNode | None:
    """Return the kth node from the end (1-indexed)."""
    # Advance lead pointer k steps ahead
    lead = head
    for _ in range(k):
        if not lead:
            return None  # List shorter than k
        lead = lead.next
    
    # Move both until lead hits end
    follow = head
    while lead:
        lead = lead.next
        follow = follow.next
    
    return follow
```

---

## The Dummy Node Pattern

A sentinel node that simplifies edge case handling by ensuring the list always has a "previous" node, even at the head.

### Problem It Solves

Without a dummy node, insertion/deletion at the head requires special handling:

```python
# Without dummy: messy conditional logic
if not head:
    head = new_node
else:
    # Find insertion point...
```

### Implementation

```python
def insert_sorted(head: ListNode | None, val: int) -> ListNode:
    """Insert value maintaining sorted order."""
    dummy = ListNode(0)  # Value doesn't matter
    dummy.next = head
    
    current = dummy
    while current.next and current.next.val < val:
        current = current.next
    
    # Insert after current
    new_node = ListNode(val, current.next)
    current.next = new_node
    
    return dummy.next  # Return actual head, not dummy
```

### Common Use Cases

| Scenario | Benefit |
|----------|---------|
| Merge two sorted lists | Uniform handling of initial nodes |
| Remove duplicates | No special case for head removal |
| Partition around value | Clean separation of < and ≥ partitions |
| Reverse sublists | Consistent "previous" pointer always exists |

### Pattern Template

```python
def dummy_pattern(head: ListNode | None) -> ListNode:
    """Template for dummy node usage."""
    dummy = ListNode(0)
    dummy.next = head
    
    # Work with 'current', starting from dummy
    current = dummy
    while current.next:
        # ... logic here ...
        current = current.next
    
    return dummy.next  # Always return this, never dummy
```

---

## Time and Space Complexity

### Operation Complexities

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Access by index | O(n) | O(1) | Must traverse from head |
| Search (unsorted) | O(n) | O(1) | Linear scan required |
| Insert at head | O(1) | O(1) | Just update pointers |
| Insert at tail | O(n) | O(1) | Must traverse to end |
| Insert at position | O(n) | O(1) | Find position first |
| Delete by reference | O(1)* | O(1) | *Copy-next trick |
| Delete by value | O(n) | O(1) | Search + delete |
| Reverse in-place | O(n) | O(1) | Iterative approach |
| Merge two lists | O(n+m) | O(1) | In-place possible |

### Space Complexity Notes

- **Iterative algorithms**: Typically O(1) auxiliary space
- **Recursive algorithms**: O(n) stack space (depth = list length)
- **Output construction**: O(k) for k new nodes created

### Dummy Node Overhead

- **Time**: O(1) to create
- **Space**: O(1) — single extra node, eligible for GC after return

---

## Utility Functions

### Building Lists

#### From Python List

```python
def build_list(values: list[int]) -> ListNode | None:
    """Convert Python list to linked list. O(n) time."""
    if not values:
        return None
    
    head = ListNode(values[0])
    current = head
    
    for val in values[1:]:
        current.next = ListNode(val)
        current = current.next
    
    return head
```

#### From Iterable (Generator-friendly)

```python
def build_list_iter(values: list[int]) -> ListNode | None:
    """Build list using dummy node pattern."""
    dummy = ListNode(0)
    current = dummy
    
    for val in values:
        current.next = ListNode(val)
        current = current.next
    
    return dummy.next
```

### Printing Lists

#### Compact Representation

```python
def list_to_string(head: ListNode | None) -> str:
    """Convert linked list to '1 -> 2 -> 3' format."""
    values = []
    current = head
    while current:
        values.append(str(current.val))
        current = current.next
    return " -> ".join(values) if values else "Empty"
```

#### With Cycle Detection

```python
def list_to_string_safe(head: ListNode | None, max_nodes: int = 100) -> str:
    """Convert to string with cycle protection."""
    values = []
    current = head
    visited = set()
    
    while current and len(values) < max_nodes:
        if id(current) in visited:
            values.append(f"(cycle to {current.val})")
            break
        visited.add(id(current))
        values.append(str(current.val))
        current = current.next
    
    return " -> ".join(values) if values else "Empty"
```

### List Comparison

```python
def lists_equal(a: ListNode | None, b: ListNode | None) -> bool:
    """Check if two lists have identical values in order."""
    while a and b:
        if a.val != b.val:
            return False
        a = a.next
        b = b.next
    return a is None and b is None  # Both exhausted
```

### Reversal

```python
def reverse_list(head: ListNode | None) -> ListNode | None:
    """Reverse list in-place. O(n) time, O(1) space."""
    prev = None
    current = head
    
    while current:
        next_temp = current.next
        current.next = prev
        prev = current
        current = next_temp
    
    return prev  # New head
```

### Deep Copy

```python
def copy_list(head: ListNode | None) -> ListNode | None:
    """Create independent copy of list. O(n) time, O(n) space."""
    if not head:
        return None
    
    new_head = ListNode(head.val)
    old_current = head.next
    new_current = new_head
    
    while old_current:
        new_current.next = ListNode(old_current.val)
        new_current = new_current.next
        old_current = old_current.next
    
    return new_head
```

---

## Common Pitfalls

### 1. Losing Reference to Head

```python
# WRONG: head is lost
while head:
    head = head.next  # Original head gone forever

# RIGHT: Use temporary pointer
current = head
while current:
    current = current.next
```

### 2. Modifying List While Traversing

```python
# DANGEROUS: Modifying .next during iteration
while current:
    current.next = something  # Lost rest of list!
    current = current.next
```

### 3. Off-by-One in Dummy Pattern

```python
# WRONG: Returning dummy instead of dummy.next
def bad_function(head):
    dummy = ListNode(0, head)
    # ... operations ...
    return dummy  # Includes sentinel 0!

# RIGHT: Always return dummy.next
```

### 4. Cycle Creation

```python
# WRONG: Self-reference or backward link
tail.next = head  # Creates cycle!

# Check with Floyd's algorithm before assuming termination
```

### 5. Assuming Input Is Unmodified

```python
# Document if your function mutates input
def destructive_reverse(head):  # Caller loses original list
    ...

def non_destructive_reverse(head):  # Preserves input
    return reverse_list(copy_list(head))
```

---

## Quick Reference Card

```python
# Definition
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

# Build
head = build_list([1, 2, 3])

# Traverse
while node:
    node = node.next

# Dummy pattern
dummy = ListNode(0, head)
# ... work with dummy ...
return dummy.next

# Reverse
prev, curr = None, head
while curr:
    curr.next, prev, curr = prev, curr, curr.next
return prev
```

---

*Document Version: 1.0*  
*Last Updated: June 2026*
