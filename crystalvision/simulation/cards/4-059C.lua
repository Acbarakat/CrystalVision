-- Thief (4-059C): When Thief leaves the field, your opponent puts the top card
-- of his/her deck into the Break Zone.
return {
    on_leave_field = function(ctx) ctx:mill("opponent", 1) end,
}
