-- Ramza (4-117R): When a Forward you control is put from the field into the
-- Break Zone, activate Ramza.
-- 《ダル》: Choose 1 Forward. It gains Haste until the end of the turn.
-- 《ダル》: Choose 1 Forward. It gains +1000 power until the end of the turn.
local FORWARD = { kind = "Forward" }
local function boost(apply)
    return {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then apply(target) end
        end,
    }
end

return {
    global_leave = true,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" or ctx:event_player() ~= ctx.controller then return end
        if not ctx.event.was_forward then return end
        local ramza = ctx:source()
        if ramza and ramza:is_on_field() then ramza:activate() end
    end,
    activated = boost(function(target) target:grant_keyword("Haste") end),
    activated2 = boost(function(target) target:gain_power(1000) end),
}
