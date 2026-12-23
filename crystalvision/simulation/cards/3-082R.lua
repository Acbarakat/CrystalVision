-- Scarmiglione (3-082R): When Scarmiglione enters the field from the Break
-- Zone, choose 1 Forward. Deal it damage equal to half of Scarmiglione's
-- power (round up to the nearest 1000).
-- Living Dead 《S》: When Scarmiglione is put from the field into the Break
-- Zone during this turn, return Scarmiglione to the field. It gains +2000
-- power until the end of the turn.
return {
    on_enter = function(ctx)
        if ctx:entered_from() ~= "break_zone" then return end
        local target = ctx:choose_target({ kind = "Forward" })
        if target then
            target:deal_damage(math.ceil(ctx:source():power() / 2000) * 1000)
        end
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            ctx:source():grant_trigger("leave_field", function(trigger_ctx)
                if trigger_ctx:leave_zone() ~= "break_zone" then return end
                local returned = trigger_ctx:return_source_to_field(false)
                if returned then returned:gain_power(2000) end
            end)
        end,
    },
}
