-- Wedge (4-076R): When Wedge enters the field, you may search for 1 [Job
-- (AVALANCHE Operative)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", job = "AVALANCHE Operative" })
        if card then ctx:add_to_hand(card) end
    end,
}
