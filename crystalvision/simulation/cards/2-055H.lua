-- Kan-E-Senna (Backup): EX BURST When Kan-E-Senna enters the field, choose 1
-- Forward of cost 5 or more opponent controls. Break it.
local function break_big(ctx)
    local target = ctx:choose_target({
        kind = "Forward", scope = "opponent", min_cost = 5,
    })
    if target then target:destroy() end
end
return { on_enter = break_big, on_ex_burst = break_big }
