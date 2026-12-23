-- Rikku (Backup): EX BURST When Rikku enters the field, activate all the
-- Forwards you control.
local function activate_forwards(ctx)
    for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
        forward:activate()
    end
end
return { on_enter = activate_forwards, on_ex_burst = activate_forwards }
