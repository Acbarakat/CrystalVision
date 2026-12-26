-- Undead Princess (8-071H): When Undead Princess enters the field, choose 1
-- Forward. If your opponent doesn't pay 《3》, it cannot attack or block this
-- turn.
-- Put 2 Earth Backups into the Break Zone: Play Undead Princess onto the field
-- dull. You can only use this ability if Undead Princess is in the Break Zone.
-- BLOCKED (not scripted): "Put 2 Earth Backups into the Break Zone: ... if
-- Undead Princess is in the Break Zone." (needs abilities usable from the Break
-- Zone)
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target and not ctx:may_pay({ "any", "any", "any" }, "opponent") then
            target:grant_keyword("Cannot Attack")
            target:grant_keyword("Cannot Block")
        end
    end,
}
