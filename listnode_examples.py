"""
ListNode Operations - A Complete Reference
==========================================

A ListNode is the building block of a singly linked list.
Each node holds a value and a pointer to the next node.
"""


class ListNode:
    """Basic node class for singly linked list."""
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

    def __repr__(self):
        """String representation for debugging."""
        return f"ListNode({self.val})"


# =============================================================================
# 1. CREATION
# =============================================================================

def create_from_list(values):
    """Create a linked list from a Python list. Returns head node."""
    if not values:
        return None
    head = ListNode(values[0])
    current = head
    for val in values[1:]:
        current.next = ListNode(val)
        current = current.next
    return head


def create_manual():
    """Manual node-by-node creation."""
    # 1 -> 2 -> 3
    node1 = ListNode(1)
    node2 = ListNode(2)
    node3 = ListNode(3)
    node1.next = node2
    node2.next = node3
    return node1  # head


# =============================================================================
# 2. TRAVERSAL & PRINTING
# =============================================================================

def to_list(head):
    """Convert linked list to Python list (traversal)."""
    result = []
    current = head
    while current:
        result.append(current.val)
        current = current.next
    return result


def print_list(head):
    """Print the linked list in readable format."""
    values = to_list(head)
    print(" -> ".join(map(str, values)) + " -> None")


def get_length(head):
    """Count nodes in the list."""
    count = 0
    current = head
    while current:
        count += 1
        current = current.next
    return count


# =============================================================================
# 3. INSERTION
# =============================================================================

def insert_at_head(head, val):
    """Insert new node at the beginning. Returns new head."""
    new_node = ListNode(val, head)
    return new_node


def insert_at_tail(head, val):
    """Insert new node at the end. Returns head (unchanged unless empty)."""
    new_node = ListNode(val)
    if not head:
        return new_node
    current = head
    while current.next:
        current = current.next
    current.next = new_node
    return head


def insert_at_position(head, val, position):
    """Insert at specific position (0-indexed). Returns head."""
    if position == 0:
        return insert_at_head(head, val)
    
    new_node = ListNode(val)
    current = head
    idx = 0
    
    while current and idx < position - 1:
        current = current.next
        idx += 1
    
    if not current:
        raise IndexError(f"Position {position} out of bounds")
    
    new_node.next = current.next
    current.next = new_node
    return head


# =============================================================================
# 4. DELETION
# =============================================================================

def delete_at_head(head):
    """Remove first node. Returns new head."""
    if not head:
        return None
    return head.next


def delete_at_tail(head):
    """Remove last node. Returns head."""
    if not head or not head.next:
        return None
    current = head
    while current.next.next:
        current = current.next
    current.next = None
    return head


def delete_by_value(head, val):
    """Remove first occurrence of value. Returns head."""
    if not head:
        return None
    if head.val == val:
        return head.next
    
    current = head
    while current.next:
        if current.next.val == val:
            current.next = current.next.next
            return head
        current = current.next
    
    return head  # Value not found


# =============================================================================
# 5. REVERSAL
# =============================================================================

def reverse(head):
    """Reverse the entire list. Returns new head."""
    prev = None
    current = head
    while current:
        next_temp = current.next
        current.next = prev
        prev = current
        current = next_temp
    return prev


def reverse_recursive(head):
    """Recursive reversal."""
    if not head or not head.next:
        return head
    new_head = reverse_recursive(head.next)
    head.next.next = head
    head.next = None
    return new_head


# =============================================================================
# 6. SEARCH & UTILITY
# =============================================================================

def find(head, val):
    """Find first node with value. Returns node or None."""
    current = head
    while current:
        if current.val == val:
            return current
        current = current.next
    return None


def get_nth_from_end(head, n):
    """Get nth node from end (1-indexed)."""
    # Two-pointer technique
    fast = head
    for _ in range(n):
        if not fast:
            return None
        fast = fast.next
    
    slow = head
    while fast:
        slow = slow.next
        fast = fast.next
    return slow


def has_cycle(head):
    """Detect if list has a cycle (Floyd's algorithm)."""
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow == fast:
            return True
    return False


# =============================================================================
# DEMONSTRATION / TESTS
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LISTNODE OPERATIONS DEMO")
    print("=" * 60)
    
    # 1. Creation
    print("\n1. CREATION")
    head = create_from_list([1, 2, 3, 4, 5])
    print(f"Created from list [1,2,3,4,5]: {to_list(head)}")
    
    # 2. Traversal
    print("\n2. TRAVERSAL")
    print("Visual: ", end="")
    print_list(head)
    print(f"Length: {get_length(head)}")
    
    # 3. Insertion
    print("\n3. INSERTION")
    head = insert_at_head(head, 0)
    print(f"Insert 0 at head: {to_list(head)}")
    
    head = insert_at_tail(head, 6)
    print(f"Insert 6 at tail: {to_list(head)}")
    
    head = insert_at_position(head, 99, 3)
    print(f"Insert 99 at position 3: {to_list(head)}")
    
    # 4. Deletion
    print("\n4. DELETION")
    head = delete_at_head(head)
    print(f"Delete head: {to_list(head)}")
    
    head = delete_at_tail(head)
    print(f"Delete tail: {to_list(head)}")
    
    head = delete_by_value(head, 99)
    print(f"Delete value 99: {to_list(head)}")
    
    # 5. Reversal
    print("\n5. REVERSAL")
    head = reverse(head)
    print(f"Reversed (iterative): {to_list(head)}")
    
    head = reverse_recursive(head)
    print(f"Reversed back (recursive): {to_list(head)}")
    
    # 6. Search & Utility
    print("\n6. SEARCH & UTILITY")
    node = find(head, 3)
    print(f"Find value 3: {node}")
    
    node = get_nth_from_end(head, 2)
    print(f"2nd from end: {node.val if node else None}")
    
    print(f"Has cycle? {has_cycle(head)}")
    
    # Create cycle to test detection
    tail = head
    while tail.next:
        tail = tail.next
    tail.next = head  # Point tail to head (cycle!)
    print(f"After creating cycle: {has_cycle(head)}")
    tail.next = None  # Break cycle for clean exit
    
    print("\n" + "=" * 60)
    print("ALL OPERATIONS COMPLETED SUCCESSFULLY")
    print("=" * 60)
