-- Izana (3-049C): When Izana enters the field, you may search for 1 [Job
-- (Chocobo)] or [Card Name (Chocobo)] and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ any_of = { { job = "Chocobo" }, { name = "Chocobo" } } })
        if card then ctx:add_to_hand(card) end
    end,
}
