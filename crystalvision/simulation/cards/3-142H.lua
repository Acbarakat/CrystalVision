-- Famed Mimic Gogo (3-142H): If your opponent doesn't control Forwards, put
-- Famed Mimic Gogo into the Break Zone.
-- Power Hit 《S》: Choose 1 Forward. Put it into the Break Zone. You can only
-- use this ability if Famed Mimic Gogo has received damage this turn.
return {
    -- A state-triggered auto-ability (CR 11.8.18, Game Research ruling).
    state_trigger = {
        condition = { kind = "Forward", scope = "opponent", max = 0 },
        on_resolve = function(ctx)
            ctx:source():put_in_break_zone()
        end,
    },
    activated = {
        special_discard = true,
        condition = function(ctx) return ctx:source():damage() > 0 end,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:put_in_break_zone() end
        end,
    },
}
