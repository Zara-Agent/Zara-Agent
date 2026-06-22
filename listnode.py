"""Working ListNode implementation with utilities."""

class ListNode:
    """A node in a singly linked list."""
    
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next
    
    def __repr__(self):
        return f"ListNode({self.val})"


def build_list(values):
    """Build a linked list from a Python list. Returns head node."""
    if not values:
        return None
    dummy = ListNode(0)
    curr = dummy
    for v in values:
        curr.next = ListNode(v)
        curr = curr.next
    return dummy.next


def to_list(head):
    """Convert linked list to Python list."""
    result = []
    curr = head
    while curr:
        result.append(curr.val)
        curr = curr.next
    return result


def get_length(head):
    """Return number of nodes."""
    length = 0
    curr = head
    while curr:
        length += 1
        curr = curr.next
    return length


def find_middle(head):
    """Return middle node using slow/fast pointers."""
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
    return slow


def reverse_list(head):
    """Reverse linked list iteratively. Returns new head."""
    prev = None
    curr = head
    while curr:
        next_temp = curr.next
        curr.next = prev
        prev = curr
        curr = next_temp
    return prev


def merge_two_lists(l1, l2):
    """Merge two sorted lists. Returns new head."""
    dummy = ListNode(0)
    curr = dummy
    
    while l1 and l2:
        if l1.val < l2.val:
            curr.next = l1
            l1 = l1.next
        else:
            curr.next = l2
            l2 = l2.next
        curr = curr.next
    
    curr.next = l1 if l1 else l2
    return dummy.next


if __name__ == "__main__":
    # Quick sanity tests
    print("=== ListNode Tests ===")
    
    # Test build + to_list
    head = build_list([1, 2, 3, 4, 5])
    assert to_list(head) == [1, 2, 3, 4, 5], "build/to_list failed"
    print("✓ build_list / to_list")
    
    # Test length
    assert get_length(head) == 5, "get_length failed"
    print("✓ get_length")
    
    # Test middle
    mid = find_middle(head)
    assert mid.val == 3, f"find_middle failed, got {mid.val}"
    print("✓ find_middle")
    
    # Test reverse
    rev = reverse_list(head)
    assert to_list(rev) == [5, 4, 3, 2, 1], "reverse_list failed"
    print("✓ reverse_list")
    
    # Test merge
    l1 = build_list([1, 3, 5])
    l2 = build_list([2, 4, 6])
    merged = merge_two_lists(l1, l2)
    assert to_list(merged) == [1, 2, 3, 4, 5, 6], "merge failed"
    print("✓ merge_two_lists")
    
    print("\nAll tests passed. Import with: from listnode import ListNode, build_list, to_list")
