-- Prishe (4-092H): If you control 4 or more Earth Backups, Prishe gains +2000
-- power and Brave.
-- When Prishe is put from the field into the Break Zone, you may pay 《土》, if
-- you do so, play 1 [Card Name (Prishe)] from your hand onto the field dull.
local BACKUPS = { kind = "Backup", scope = "mine", element = "Earth", min = 4 }
return {
    power_grants = { { amount = 2000, scale = "self", condition = BACKUPS } },
    conditional_keywords = { { keyword = "Brave", condition = BACKUPS } },
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if not ctx:may_pay({ "Earth" }) then return end
        ctx:play_from_hand_spec({ name = "Prishe", dull = true })
    end,
}
