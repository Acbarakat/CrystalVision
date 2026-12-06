-- Leviathan: return one Forward to its owner's hand.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then target:return_to_hand() end
    end,
}
