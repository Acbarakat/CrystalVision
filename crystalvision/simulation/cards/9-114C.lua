-- Cúchulainn, the Impure (9-114C): EX BURST Choose 1 Forward. It loses all
-- abilities until the end of the turn. Draw 1 card.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        target:suppress_abilities()
        ctx:draw(1)
    end,
}
