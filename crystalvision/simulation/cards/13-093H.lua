-- Sara (13-093H): When Sara enters the field, you may search for 1 [Job
-- (King)], [Job (Prince)] or [Job (Princess)] and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ job = { "King", "Prince", "Princess" } })
        if card then ctx:add_to_hand(card) end
    end,
}
