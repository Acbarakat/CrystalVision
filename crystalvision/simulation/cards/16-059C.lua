-- Pecciotta (16-059C): EX BURST When Pecciotta enters the field, activate all
-- the [Job (Morze's Soiree Member)] you control.
local function rally(ctx)
    for _, member in ipairs(ctx:all_matching({ scope = "mine", job = "Morze's Soiree Member" })) do
        member:activate()
    end
end
return { on_enter = rally, on_ex_burst = rally }
