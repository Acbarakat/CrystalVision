-- Chocobo (10-055H): Choose 1 Forward you control. Return it to its owner's
-- hand. Draw 1 card.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
        if not target then return end
        target:return_to_hand()
        ctx:draw(1)
    end,
}
