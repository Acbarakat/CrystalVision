-- Mog (VI) (4-140H): 《ダル》: Draw 1 card.
-- BLOCKED (not scripted): If you control 2 or more [Category (VI)] Forwards
-- other than Mog (VI), Mog (VI) cannot be chosen by your opponent's Summons or
-- abilities. unselectable_by rows have no count condition.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx) ctx:draw(1) end,
    },
}
