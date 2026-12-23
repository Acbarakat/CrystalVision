-- Chaos, Walker of the Wheel (3-071H, Summon): EX BURST Choose 1 Forward
-- opponent controls. Break it. If that Forward is put into the Break Zone,
-- your opponent may play 1 Forward from their hand onto the field.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if not target then return end
        if target:destroy() and target:in_break_zone() then
            ctx:play_from_hand_spec({ kind = "Forward", scope = "opponent", optional = true })
        end
    end,
}
