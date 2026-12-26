-- Elbis (16-003C): EX BURST When Elbis enters the field, choose 1 Forward
-- opponent controls. Deal it 3000 damage for each [Job (Morze's Soiree
-- Member)] you control.
local function elbis(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if not target then return end
    local members = ctx:count({ scope = "mine", job = "Morze's Soiree Member" })
    if members > 0 then target:deal_damage(3000 * members) end
end
return { on_enter = elbis, on_ex_burst = elbis }
