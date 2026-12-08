-- Thief: When Thief enters the field, your opponent puts the top card of
-- his/her deck into the Break Zone.
return {
    on_enter = function(ctx)
        ctx:mill("opponent", 1)
    end,
}
